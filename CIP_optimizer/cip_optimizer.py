"""
Chemical & CIP Time Optimizer
-----------------------------
Decides which fermenter batch should be transferred into which brite tank so that
cleaning (CIP) time and chemical use are minimized, while respecting tank capacity,
batch priority and the centrifuge step between fermenter and brite.

Run:  pip install -r requirements.txt
      streamlit run cip_optimizer.py
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import linear_sum_assignment

st.set_page_config(page_title="Chemical & CIP Time Optimizer", page_icon="🍺", layout="wide")

# ----------------------------------------------------------------------------
# Products, cleaning rules, labels
# ----------------------------------------------------------------------------
DH, NDH, LAGER, SELTZER, SODA = (
    "Dry-hopped beer", "Non-dry-hopped beer", "Lager", "Hard seltzer", "Soda",
)
PRODUCTS = [DH, NDH, LAGER, SELTZER, SODA]
BEERS = {DH, NDH, LAGER}
HORIZON_H = 120  # 5 days
UNASSIGNED_PENALTY = 500.0  # per unit of priority weight; only used if a batch fits nowhere

BRITE_LABELS = {
    "brite_id": "Brite tank ID",
    "capacity_bbl": "Brite capacity (bbl)",
    "current_product": "Product currently in brite",
    "empty_hour": "Brite empties at (hours from now)",
    "fills_since_clean": "Fills since last full clean (used for seltzer rule)",
}
FERM_LABELS = {
    "fermenter_id": "Fermenter ID",
    "product": "Product in fermenter (will go to brite)",
    "volume_bbl": "Batch volume (bbl)",
    "ready_hour": "Fermenter ready at (hours from now)",
    "centrifuge_hours": "Centrifuge time between fermenter and brite (hrs)",
    "priority": "Priority (1 = highest, 5 = lowest)",
}
PLAN_LABELS = {
    "fermenter": "Fermenter",
    "product": "Product being transferred",
    "priority": "Priority (1 = highest)",
    "volume_bbl": "Batch volume (bbl)",
    "brite": "Assigned brite tank",
    "brite_capacity": "Brite capacity (bbl)",
    "fill_pct": "Brite fill % after transfer",
    "previous_product": "Product previously in brite",
    "cip_type": "CIP type required",
    "cip_hours": "CIP duration (hrs)",
    "brite_empties": "Brite empties at",
    "cip_done": "Brite clean & ready at",
    "fermenter_ready": "Fermenter batch ready after centrifuge at",
    "transfer_start": "Transfer into brite starts at",
    "fermenter_wait_h": "Batch waits for brite (hrs)",
    "brite_idle_h": "Brite sits clean & idle (hrs)",
    "seltzer_fill_no": "Seltzer fill # since last clean",
}


def norm_product(x):
    s = str(x).strip().lower().replace("_", " ").replace("-", " ")
    if "seltzer" in s:
        return SELTZER
    if "soda" in s:
        return SODA
    if "lager" in s:
        return LAGER
    if "non" in s:
        return NDH
    if "dry" in s or s in ("dh", "dh beer"):
        return DH
    if "beer" in s or "ale" in s or "ipa" in s:
        return NDH
    raise ValueError(f"Unrecognized product '{x}'. Use one of: {', '.join(PRODUCTS)}")


def cip_rule(prev, nxt, fills_since_clean, seltzer_limit):
    """Return 'None', 'Acid' or 'Full' for a previous-product -> next-product change."""
    if prev == SELTZER:
        if nxt == SELTZER:
            return "Full" if fills_since_clean + 1 >= seltzer_limit else "None"
        return "Full"
    if prev == SODA:
        return "Acid" if nxt == SODA else "Full"
    if prev == DH:
        return "Acid" if nxt == DH else "Full"
    if prev == LAGER:
        return "Acid" if nxt in BEERS else "Full"
    if prev == NDH:  # non-dry-hopped -> any beer needs no clean
        return "None" if nxt in BEERS else "Full"
    return "Full"


# ----------------------------------------------------------------------------
# Sample data
# ----------------------------------------------------------------------------
def sample_brites():
    return pd.DataFrame({
        "brite_id": [f"BT-{i}" for i in range(1, 11)],
        "capacity_bbl": [100, 100, 120, 120, 60, 100, 100, 80, 120, 100],
        "current_product": [DH, NDH, SELTZER, SELTZER, SODA, LAGER, DH, SODA, NDH, LAGER],
        "empty_hour": [30, 14, 10, 6, 20, 40, 52, 66, 78, 100],
        "fills_since_clean": [1, 1, 3, 1, 1, 1, 1, 1, 1, 1],
    })


def sample_ferms():
    return pd.DataFrame({
        "fermenter_id": [f"FV-{i}" for i in range(1, 11)],
        "product": [DH, NDH, SELTZER, SELTZER, SODA, LAGER, DH, SODA, NDH, LAGER],
        "volume_bbl": [90, 95, 110, 115, 55, 100, 95, 70, 110, 95],
        "ready_hour": [4, 10, 12, 26, 8, 36, 48, 60, 72, 96],
        "centrifuge_hours": [6, 5, 4, 4, 3, 6, 6, 3, 5, 6],
        "priority": [1, 2, 1, 3, 2, 2, 1, 3, 2, 3],
    })


def to_csv_bytes(df):
    return df.to_csv(index=False).encode()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.title("🍺 Chemical & CIP Time Optimizer")
st.caption("Decides which fermenter batch goes into which brite tank so that cleaning (CIP) time and "
           "chemical use are minimized, while respecting tank capacity, batch priority and centrifuge time.")

with st.sidebar:
    st.header("1. Upload data")
    brite_file = st.file_uploader(
        "Brite tanks CSV: the 10 brite tanks, what is in them now, and the hour each one empties (next 5 days)",
        type="csv")
    ferm_file = st.file_uploader(
        "Fermenters CSV: fermenter batches that become ready in the next 5 days, incl. centrifuge time",
        type="csv")
    use_sample = st.checkbox("Use built-in sample data instead", value=brite_file is None and ferm_file is None)
    st.download_button("⬇ Download brite tanks CSV template", to_csv_bytes(sample_brites()),
                       "sample_brites.csv")
    st.download_button("⬇ Download fermenters CSV template", to_csv_bytes(sample_ferms()),
                       "sample_fermenters.csv")

    st.header("2. Cleaning durations")
    acid_h = st.number_input("Acid clean duration (hours)", 0.0, 12.0, 2.0, 0.5)
    full_h = st.number_input("Full clean duration (hours)", 0.0, 24.0, 4.0, 0.5)
    seltzer_limit = st.number_input(
        "Hard seltzer: fill number that requires a clean", 2, 10, 4, 1,
        help="Seltzer into a brite that held seltzer needs no CIP until this fill number (default: the 4th fill).")

    st.header("3. Optimizer priorities (weights)")
    st.caption("Higher weight = the optimizer works harder to avoid that cost.")
    w_cip = st.slider("Weight: cleaning (CIP) hours & chemical use", 0.0, 10.0, 4.0, 0.5)
    w_wait = st.slider("Weight: batch waiting for a brite (× priority)", 0.0, 10.0, 1.0, 0.5)
    w_idle = st.slider("Weight: brite sitting clean & idle", 0.0, 10.0, 0.5, 0.5)
    w_fit = st.slider("Weight: tank-size fit (avoid half-empty brites)", 0.0, 10.0, 1.0, 0.5)

    st.header("4. Clock")
    start_date = st.date_input("Date of 'hour 0' (now)", datetime.now().date())
    start_hr = st.number_input("Time of 'hour 0' (0–23 h)", 0, 23, datetime.now().hour, 1)

base_time = datetime.combine(start_date, datetime.min.time()) + timedelta(hours=int(start_hr))


def fmt(h):
    return (base_time + timedelta(hours=float(h))).strftime("%a %b %d %H:%M")


# ----------------------------------------------------------------------------
# Explanations (visible before running)
# ----------------------------------------------------------------------------
with st.expander("📋 Cleaning (CIP) rules used", expanded=False):
    st.markdown(f"""
| Product previously in brite → product going in | Cleaning required |
|---|---|
| Hard seltzer → hard seltzer | **None** until fill #{seltzer_limit}; the #{seltzer_limit}th fill needs a **full** clean ({full_h:g} h) |
| Lager → any beer | **Acid** clean ({acid_h:g} h) |
| Non-dry-hopped beer → dry-hopped or other beer | **None** |
| Dry-hopped → dry-hopped | **Acid** clean ({acid_h:g} h) |
| Dry-hopped → anything else | **Full** clean ({full_h:g} h) |
| Soda → soda | **Acid** clean ({acid_h:g} h) |
| Soda → anything else | **Full** clean ({full_h:g} h) |
| *Not specified, so assumed:* seltzer → other, anything → seltzer/soda, lager → non-beer, non-dry-hopped → seltzer/soda | **Full** clean ({full_h:g} h) |
""")

with st.expander("🧠 How the optimizer chooses a brite tank for each fermenter", expanded=True):
    st.markdown(f"""
**Step 1 – Capacity check.** A fermenter batch can only go into a brite whose capacity (bbl) is **at least
the batch volume (bbl)**. Brites that are too small are disqualified for that batch.

**Step 2 – Find the cleaning needed.** For every allowed fermenter → brite pairing, look at the product
**currently in the brite** and the product **coming from the fermenter**, and apply the CIP rules above.
The result is *None* (0 h), *Acid* ({acid_h:g} h) or *Full* ({full_h:g} h).

**Step 3 – Work out the timing for that pairing.**
- *Brite ready at* = hour the brite empties **+ CIP duration**
- *Batch ready at* = hour the fermenter is ready **+ centrifuge time**
- *Transfer starts at* = the **later** of the two (the transfer can't begin until both are ready)
- *Batch waits (hrs)* = transfer start − batch ready (the beer is stuck waiting for the brite)
- *Brite idle (hrs)* = transfer start − brite ready (the clean brite is stuck waiting for the beer)

**Step 4 – Give each pairing a cost score** (lower is better):

`cost = {w_cip:g} × CIP hours`  
`+ {w_wait:g} × priority weight × batch waiting hours`  
`+ {w_idle:g} × brite idle hours`  
`+ {w_fit:g} × 10 × (1 − batch volume ÷ brite capacity)`

Priority weight = 6 − priority, so a priority 1 batch counts 5×, a priority 5 batch counts 1×. This means
high-priority batches are protected from waiting. The last term mildly discourages putting a small
batch in a big tank.

**Step 5 – Choose the best overall plan (not just the best brite for each batch).** The optimizer
(a linear-sum assignment solver) picks **one brite per fermenter, each brite used once**, so that the
**total cost of all pairings together is as low as possible**. This is why a batch may not get its own
individually cheapest brite: another batch may benefit more from that tank (e.g. it avoids a 4-hour
clean), so the overall plan is better.

**Step 6 – Unassigned batches.** If there are more fermenters than brites, or a batch fits no brite,
the lowest-priority batches are left **UNASSIGNED** (penalty = {UNASSIGNED_PENALTY:g} × priority weight, far
larger than any normal cost, so a batch is only skipped when it truly can't be placed).

After you click **Optimize**, the tab *"Why each brite was chosen"* shows this scoring for every fermenter.
""")

# ----------------------------------------------------------------------------
# Load & validate data
# ----------------------------------------------------------------------------
if use_sample and brite_file is None and ferm_file is None:
    brites, ferms = sample_brites(), sample_ferms()
elif brite_file is not None and ferm_file is not None:
    brites, ferms = pd.read_csv(brite_file), pd.read_csv(ferm_file)
else:
    st.info("Upload both CSVs in the sidebar (or tick **Use built-in sample data**) to begin.")
    st.stop()

try:
    brites.columns = [c.strip().lower() for c in brites.columns]
    ferms.columns = [c.strip().lower() for c in ferms.columns]
    need_b = {"brite_id", "capacity_bbl", "current_product", "empty_hour"}
    need_f = {"fermenter_id", "product", "volume_bbl", "ready_hour", "centrifuge_hours"}
    if need_b - set(brites.columns):
        raise ValueError(f"Brite CSV is missing columns: {sorted(need_b - set(brites.columns))}")
    if need_f - set(ferms.columns):
        raise ValueError(f"Fermenter CSV is missing columns: {sorted(need_f - set(ferms.columns))}")
    if "fills_since_clean" not in brites:
        brites["fills_since_clean"] = 1
    if "priority" not in ferms:
        ferms["priority"] = 3
    brites["current_product"] = brites["current_product"].map(norm_product)
    ferms["product"] = ferms["product"].map(norm_product)
    brites["fills_since_clean"] = brites["fills_since_clean"].fillna(1).astype(int)
    ferms["priority"] = ferms["priority"].fillna(3).clip(1, 5).astype(int)
except Exception as e:
    st.error(str(e))
    st.stop()

if (brites["empty_hour"] > HORIZON_H).any() or (ferms["ready_hour"] > HORIZON_H).any():
    st.warning("Some times fall outside the 5-day (120 hour) window.")

brites = brites.reset_index(drop=True)
ferms = ferms.reset_index(drop=True)

st.header("Input data")
c1, c2 = st.columns(2)
c1.subheader("Brite tanks: current contents & expected emptying time")
c1.dataframe(brites.rename(columns=BRITE_LABELS), width="stretch", hide_index=True)
c2.subheader("Fermenters: batches becoming ready in the next 5 days")
c2.dataframe(ferms.rename(columns=FERM_LABELS), width="stretch", hide_index=True)


# ----------------------------------------------------------------------------
# Core evaluation
# ----------------------------------------------------------------------------
CIP_HOURS = {"None": 0.0, "Acid": acid_h, "Full": full_h}


def row(df, i):
    return next(df.loc[[i]].itertuples())


def priority_weight(p):
    return 6 - p  # priority 1 (highest) -> 5, priority 5 -> 1


def evaluate(f, b):
    """Timing, cleaning and cost breakdown for putting fermenter f into brite b (None if too small)."""
    if b.capacity_bbl < f.volume_bbl:
        return None
    cip_type = cip_rule(b.current_product, f.product, b.fills_since_clean, seltzer_limit)
    cip_h = CIP_HOURS[cip_type]
    brite_ready = b.empty_hour + cip_h
    ferm_ready = f.ready_hour + f.centrifuge_hours
    start = max(brite_ready, ferm_ready)
    wait, idle = start - ferm_ready, start - brite_ready
    fill_pct = 100 * f.volume_bbl / b.capacity_bbl
    seltzer_chain = b.current_product == SELTZER and f.product == SELTZER and cip_type == "None"
    c_cip = w_cip * cip_h
    c_wait = w_wait * priority_weight(f.priority) * wait
    c_idle = w_idle * idle
    c_fit = w_fit * 10 * (1 - fill_pct / 100)
    return dict(cip_type=cip_type, cip_h=cip_h, brite_ready=brite_ready, ferm_ready=ferm_ready,
                start=start, wait=wait, idle=idle, fill_pct=fill_pct,
                new_fills=b.fills_since_clean + 1 if seltzer_chain else 1,
                c_cip=c_cip, c_wait=c_wait, c_idle=c_idle, c_fit=c_fit,
                total=c_cip + c_wait + c_idle + c_fit)


def optimize():
    nF, nB = len(ferms), len(brites)
    cost = np.full((nF, nB + nF), 1e7)
    for i in range(nF):
        f = row(ferms, i)
        for j in range(nB):
            m = evaluate(f, row(brites, j))
            cost[i, j] = 1e6 if m is None else m["total"]
        cost[i, nB + i] = UNASSIGNED_PENALTY * priority_weight(f.priority)
    rows, cols = linear_sum_assignment(cost)
    return {int(r): (int(c) if c < nB else None) for r, c in zip(rows, cols)}


def baseline():
    """Naive: earliest-ready fermenter takes the earliest-emptying brite that it fits in."""
    used, out = set(), {}
    for i in ferms.sort_values("ready_hour").index:
        f = row(ferms, i)
        cands = [j for j in brites.sort_values("empty_hour").index
                 if j not in used and brites.loc[j, "capacity_bbl"] >= f.volume_bbl]
        out[int(i)] = int(cands[0]) if cands else None
        if cands:
            used.add(cands[0])
    return out


def build_plan(assign):
    rows = []
    for i, j in assign.items():
        f = row(ferms, i)
        if j is None:
            rows.append(dict(fermenter=f.fermenter_id, product=f.product, priority=f.priority,
                             volume_bbl=f.volume_bbl, brite="UNASSIGNED", fidx=i, bidx=None))
            continue
        b = row(brites, j)
        m = evaluate(f, b)
        rows.append(dict(
            fermenter=f.fermenter_id, product=f.product, priority=f.priority, volume_bbl=f.volume_bbl,
            brite=b.brite_id, brite_capacity=b.capacity_bbl, fill_pct=round(m["fill_pct"], 1),
            previous_product=b.current_product, cip_type=m["cip_type"], cip_hours=m["cip_h"],
            brite_empties=b.empty_hour, cip_done=m["brite_ready"], fermenter_ready=m["ferm_ready"],
            transfer_start=m["start"], fermenter_wait_h=m["wait"], brite_idle_h=m["idle"],
            seltzer_fill_no=m["new_fills"] if (b.current_product == SELTZER and f.product == SELTZER)
            else None,
            fidx=i, bidx=j))
    return pd.DataFrame(rows)


def kpis(plan):
    a = plan[plan["brite"] != "UNASSIGNED"]
    if a.empty:
        return dict(cip=0, acid=0, full=0, wait=0, pwait=0, unassigned=len(plan))
    return dict(
        cip=a["cip_hours"].sum(),
        acid=int((a["cip_type"] == "Acid").sum()),
        full=int((a["cip_type"] == "Full").sum()),
        wait=a["fermenter_wait_h"].sum(),
        pwait=(a["fermenter_wait_h"] * a["priority"].map(priority_weight)).sum(),
        unassigned=int((plan["brite"] == "UNASSIGNED").sum()),
    )


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
if st.button("⚙️ Optimize brite assignments", type="primary", width="stretch"):
    st.session_state["run"] = True
if not st.session_state.get("run"):
    st.stop()

assign = optimize()
opt_plan = build_plan(assign)
base_plan = build_plan(baseline())
ko, kb = kpis(opt_plan), kpis(base_plan)

st.divider()
st.header("Results")
st.caption("Green/negative deltas = improvement compared with a simple first-come-first-served assignment "
           "(earliest-ready fermenter → earliest-emptying brite that fits).")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total cleaning (CIP) time, hrs", f"{ko['cip']:g}", f"{ko['cip'] - kb['cip']:+g} h", delta_color="inverse")
m2.metric(f"Acid cleans ({acid_h:g} h each)", ko["acid"], f"{ko['acid'] - kb['acid']:+d}", delta_color="inverse")
m3.metric(f"Full cleans ({full_h:g} h each)", ko["full"], f"{ko['full'] - kb['full']:+d}", delta_color="inverse")
m4.metric("Total time batches wait for a brite, hrs", f"{ko['wait']:g}", f"{ko['wait'] - kb['wait']:+g} h",
          delta_color="inverse")
m5.metric("Batches with no brite (unassigned)", ko["unassigned"], f"{ko['unassigned'] - kb['unassigned']:+d}",
          delta_color="inverse")

if ko["unassigned"]:
    st.warning("These fermenters could not be assigned (not enough brites, or no brite large enough): "
               + ", ".join(opt_plan.loc[opt_plan["brite"] == "UNASSIGNED", "fermenter"]))
if "transfer_start" in opt_plan:
    late = opt_plan[opt_plan["transfer_start"] > HORIZON_H]
    if len(late):
        st.warning("These transfers would start after the 5-day (120 h) window: " + ", ".join(late["fermenter"]))

tab1, tab2, tab3, tab4 = st.tabs([
    "📅 Transfer schedule", "📊 Brite timeline (Gantt)", "🧠 Why each brite was chosen",
    "🧪 Optimized vs. first-come-first-served"])

with tab1:
    st.subheader("Which fermenter goes into which brite, and when")
    show = opt_plan.drop(columns=["fidx", "bidx"]).copy()
    for col in ["brite_empties", "cip_done", "fermenter_ready", "transfer_start"]:
        if col in show:
            show[col] = show[col].map(lambda h: fmt(h) if pd.notna(h) else "")
    show = show[[c for c in PLAN_LABELS if c in show.columns]].rename(columns=PLAN_LABELS)
    st.dataframe(show.sort_values("Fermenter"), width="stretch", hide_index=True)
    st.download_button("⬇ Download optimized plan (CSV)",
                       to_csv_bytes(opt_plan.drop(columns=["fidx", "bidx"]).rename(columns=PLAN_LABELS)),
                       "cip_optimized_plan.csv")

with tab2:
    st.subheader("Timeline of each brite tank over the next 5 days")
    recs = []
    max_start = pd.to_numeric(opt_plan.get("transfer_start", pd.Series([0])), errors="coerce").max()
    end_h = max(HORIZON_H, (0 if pd.isna(max_start) else float(max_start)) + 6)
    by_brite = {int(r.bidx): r for r in opt_plan.itertuples() if r.brite != "UNASSIGNED"}
    for j in range(len(brites)):
        b = row(brites, j)

        def add(phase, s, e, label):
            if e > s:
                recs.append(dict(Brite=b.brite_id, Phase=phase, Start=base_time + timedelta(hours=float(s)),
                                 End=base_time + timedelta(hours=float(e)), Detail=label))
        add("Current contents (until brite empties)", 0, b.empty_hour, b.current_product)
        if j in by_brite:
            r = by_brite[j]
            if r.cip_hours > 0:
                add(f"CIP – {r.cip_type}", b.empty_hour, b.empty_hour + r.cip_hours,
                    f"{r.cip_type} clean ({r.cip_hours:g} h)")
            add("Clean & idle (waiting for batch)", r.cip_done, r.transfer_start, "Clean, waiting for batch")
            add("New batch (from transfer start)", r.transfer_start, end_h, f"{r.fermenter} – {r.product}")
        else:
            add("Unused (no batch assigned)", b.empty_hour, end_h, "No batch assigned")
    gdf = pd.DataFrame(recs)
    fig = px.timeline(
        gdf, x_start="Start", x_end="End", y="Brite", color="Phase", hover_data=["Detail"],
        color_discrete_map={
            "Current contents (until brite empties)": "#9aa5b1", "CIP – Acid": "#f2b134",
            "CIP – Full": "#d64545", "Clean & idle (waiting for batch)": "#c9d6df",
            "New batch (from transfer start)": "#2f9e6e", "Unused (no batch assigned)": "#eeeeee",
        },
        labels={"Brite": "Brite tank"},
    )
    fig.update_yaxes(autorange="reversed", title="Brite tank")
    fig.update_xaxes(title="Date / time")
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="Phase")
    st.plotly_chart(fig, width="stretch")

with tab3:
    st.subheader("Why each fermenter batch was given its brite tank")
    st.caption("Pick a fermenter to see every brite scored for it. Lower total cost = better. "
               "The ✅ row is the brite in the final plan.")
    pick = st.selectbox("Fermenter batch", ferms["fermenter_id"].tolist())
    fi = int(ferms.index[ferms["fermenter_id"] == pick][0])
    f = row(ferms, fi)
    chosen_j = assign[fi]
    brite_taken_by = {j: ferms.loc[i, "fermenter_id"] for i, j in assign.items() if j is not None}

    cand = []
    for j in range(len(brites)):
        b = row(brites, j)
        m = evaluate(f, b)
        if m is None:
            cand.append({"Brite tank": b.brite_id, "Decision": "❌ Too small for this batch",
                         "Brite capacity (bbl)": b.capacity_bbl, "Product currently in brite": b.current_product})
            continue
        decision = "✅ CHOSEN" if j == chosen_j else (
            f"Not chosen (used by {brite_taken_by[j]})" if j in brite_taken_by else "Not chosen")
        cand.append({
            "Brite tank": b.brite_id, "Decision": decision, "Brite capacity (bbl)": b.capacity_bbl,
            "Product currently in brite": b.current_product, "CIP type required": m["cip_type"],
            "CIP duration (hrs)": m["cip_h"], "Brite clean & ready at": fmt(m["brite_ready"]),
            "Batch ready after centrifuge at": fmt(m["ferm_ready"]),
            "Transfer would start at": fmt(m["start"]), "Batch waits (hrs)": m["wait"],
            "Brite idle (hrs)": m["idle"], "Fill %": round(m["fill_pct"], 1),
            "Cost: cleaning": round(m["c_cip"], 1), "Cost: batch waiting": round(m["c_wait"], 1),
            "Cost: brite idle": round(m["c_idle"], 1), "Cost: tank-size fit": round(m["c_fit"], 1),
            "TOTAL COST (lower = better)": round(m["total"], 1),
        })
    cdf = pd.DataFrame(cand)
    if "TOTAL COST (lower = better)" in cdf:
        cdf = cdf.sort_values("TOTAL COST (lower = better)", na_position="last")
    st.dataframe(cdf, width="stretch", hide_index=True)

    st.markdown("**Plain-English explanation**")
    head = (f"**{f.fermenter_id}** holds **{f.product}**, {f.volume_bbl:g} bbl, priority {f.priority}. It is "
            f"ready for transfer at **{fmt(f.ready_hour + f.centrifuge_hours)}** (fermenter ready at "
            f"{fmt(f.ready_hour)} + {f.centrifuge_hours:g} h centrifuge).")
    st.markdown(head)
    feas = [(j, evaluate(f, row(brites, j))) for j in range(len(brites))]
    feas = [(j, m) for j, m in feas if m is not None]
    if chosen_j is None:
        st.markdown("- It was **not assigned**: " + (
            "no brite is large enough." if not feas else
            "there are more batches than brites, and other batches had higher priority or lower overall cost."))
    else:
        b, m = row(brites, chosen_j), evaluate(f, row(brites, chosen_j))
        cip_text = ("no cleaning is needed" if m["cip_type"] == "None"
                    else f"it needs a **{m['cip_type']} clean ({m['cip_h']:g} h)**")
        st.markdown(
            f"- **Assigned to {b.brite_id}** ({b.capacity_bbl:g} bbl, currently {b.current_product}).\n"
            f"- Switching from {b.current_product} to {f.product}: {cip_text}.\n"
            f"- Brite empties at {fmt(b.empty_hour)} and is clean at {fmt(m['brite_ready'])}; the batch is "
            f"ready at {fmt(m['ferm_ready'])}. **Transfer starts at {fmt(m['start'])}.** The batch waits "
            f"{m['wait']:g} h and the brite sits idle {m['idle']:g} h.\n"
            f"- The batch fills {m['fill_pct']:.0f}% of the tank.\n"
            f"- Total cost for this pairing: **{m['total']:.1f}**.")
        best_j, best_m = min(feas, key=lambda t: t[1]["total"])
        if best_j == chosen_j:
            st.markdown("- This was also the **cheapest brite for this batch on its own**.")
        else:
            other = brite_taken_by.get(best_j)
            st.markdown(
                f"- The cheapest brite for this batch **on its own** was **{brites.loc[best_j, 'brite_id']}** "
                f"(cost {best_m['total']:.1f})"
                + (f", but it was given to **{other}**, because the plan with {other} there has a lower "
                   f"**combined** cost across all batches." if other else
                   ", but the combined plan is cheaper overall with the current choice."))

with tab4:
    st.subheader("Optimized plan vs. first-come-first-served")
    comp = pd.DataFrame({
        "Measure": ["Total cleaning (CIP) time, hrs", "Acid cleans", "Full cleans",
                    "Total time batches wait for a brite, hrs", "Priority-weighted waiting, hrs",
                    "Batches with no brite"],
        "Optimized plan": [ko["cip"], ko["acid"], ko["full"], ko["wait"], ko["pwait"], ko["unassigned"]],
        "First-come-first-served": [kb["cip"], kb["acid"], kb["full"], kb["wait"], kb["pwait"],
                                    kb["unassigned"]],
    })
    comp["Improvement (positive = optimizer better)"] = comp["First-come-first-served"] - comp["Optimized plan"]
    st.dataframe(comp, width="stretch", hide_index=True)
    st.caption("First-come-first-served: the earliest-ready fermenter takes the earliest-emptying brite "
               "that is large enough, ignoring cleaning requirements.")
    st.markdown("**First-come-first-served assignments (for reference)**")
    bshow = base_plan.drop(columns=["fidx", "bidx"])
    cols = [c for c in ["fermenter", "product", "brite", "previous_product", "cip_type", "cip_hours",
                        "fermenter_wait_h"] if c in bshow]
    st.dataframe(bshow[cols].rename(columns=PLAN_LABELS), width="stretch", hide_index=True)
