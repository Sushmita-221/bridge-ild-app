import numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
from plotly.subplots import make_subplots
from engine import VEHICLES, ordinate, arrange, maximum, diagrams

st.set_page_config(page_title="Bridge ILD analysis", layout="wide")
st.title("Simply supported bridge: moving load analysis")

with st.sidebar:
    L = st.number_input("Span (m)", 1.0, 200.0, 30.0, 1.0)
    name = st.selectbox("Vehicle", [*VEHICLES, "Custom"])
    loads, off = VEHICLES.get(name, VEHICLES["70R Wheeled"])
    base = pd.DataFrame({"Load (kN)": np.array(loads, float),
                         "Spacing (m)": np.diff(off, prepend=0.0)})
    st.caption("Edit any value, or add and delete rows")
    df = st.data_editor(base, num_rows="dynamic", key=name).dropna()
    both = st.checkbox("Check both travel directions", True)
if df.empty or (df < 0).any().any():
    st.error("Enter at least one axle, with no negative values."); st.stop()
loads = df["Load (kN)"].to_numpy(float)
off = np.cumsum(df["Spacing (m)"].to_numpy(float)); off -= off[0]

sections = {"L/8": L/8, "L/4": L/4, "3L/8": 3*L/8, "L/2": L/2}
def results(span, P, o):
    rows = []
    for label, f in zip(sections, (1/8, 1/4, 3/8, 1/2)):
        rows.append([label, f*span, maximum(span, P, o, f*span, "BM", both)[0],
                     abs(maximum(span, P, o, f*span, "SF", both)[0])])
    return pd.DataFrame(rows, columns=["Section", "x (m)", "Max BM (kN·m)", "Max SF (kN)"])

t1, t2, t3 = st.tabs(["Visualise", "All vehicles and spans", "T-girder design"])
with t1:
    res = results(L, loads, off)
    reaction = max(maximum(L, loads, off, 0, k, both)[0] for k in ("R left", "R right"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Max BM at listed sections", f"{res.iloc[:,2].max():,.1f} kN·m")
    c2.metric("Max reaction", f"{reaction:,.1f} kN")
    c3.metric("Vehicle total load", f"{loads.sum():,.0f} kN")
    st.dataframe(res.round(2), hide_index=True)

    a, b = st.columns(2)
    sec = a.selectbox("Section", list(sections), index=3)
    kind = b.radio("Response", ["BM", "SF"], horizontal=True)
    c = sections[sec]
    val, s_crit, rev = maximum(L, loads, off, c, kind, both)
    P, o = arrange(loads, off, rev)
    lo, hi = float(-o[-1]), float(L)
    s = st.slider("Position of left-most axle (m); starts at the critical position",
                  lo, hi, float(np.clip(s_crit, lo, hi)), 0.01, key=f"{L}{name}{sec}{kind}{val}")
    pos = s + o
    x = np.linspace(0, L, 801)
    RA, RB, V, M = diagrams(L, P, pos, x)
    now = float(ordinate(L, pos, c, kind) @ P)
    st.write(f"{kind} at {sec}: **{now:,.1f}** at this position (maximum {abs(val):,.1f}). "
             f"Reactions: left {RA:,.1f} kN, right {RB:,.1f} kN.")

    fig = make_subplots(4, 1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=(
        "Axle loads (kN)", f"Influence line for {kind} at {sec}",
        "Shear force (kN)", "Bending moment (kN·m)"))
    for q, p in zip(pos, P):
        fig.add_trace(go.Scatter(x=[q, q], y=[p, 0], mode="lines+markers+text",
                      text=[f"{p:g}", ""], textposition="top center",
                      line=dict(color="crimson", width=3)), 1, 1)
    xi = np.sort(np.append(x, [c - 1e-6, c + 1e-6]))
    fig.add_trace(go.Scatter(x=xi, y=ordinate(L, xi, c, kind), fill="tozeroy"), 2, 1)
    on = (pos >= 0) & (pos <= L)
    fig.add_trace(go.Scatter(x=pos[on], y=ordinate(L, pos[on], c, kind), mode="markers"), 2, 1)
    for row, y in ((3, V), (4, M)):
        i, j = y.argmax(), y.argmin()
        fig.add_trace(go.Scatter(x=x, y=y, fill="tozeroy"), row, 1)
        fig.add_trace(go.Scatter(x=x[[i, j]], y=y[[i, j]], mode="markers+text",
                      text=[f"max {y[i]:.1f}", f"min {y[j]:.1f}"],
                      textposition="top center", cliponaxis=False), row, 1)
    fig.add_vrect(x0=0, x1=L, opacity=0.06, line_width=0)
    fig.update_yaxes(range=[0, P.max()*1.4], row=1, col=1)
    fig.update_layout(height=950, showlegend=False)
    st.plotly_chart(fig)

with t2:
    spans = st.multiselect("Spans (m)", list(range(10, 101, 5)), list(range(25, 56, 5)))
    rows = []
    for sp in spans:
        for v, (P, o) in VEHICLES.items():
            r = results(sp, P, o)
            row = {"Span": sp, "Vehicle": v}
            for _, q in r.iterrows():
                row[f"BM {q.Section}"] = q.iloc[2]; row[f"SF {q.Section}"] = q.iloc[3]
            row["Reaction"] = max(maximum(sp, P, o, 0, k, both)[0] for k in ("R left", "R right"))
            rows.append(row)
    if rows:
        table = pd.DataFrame(rows).round(1)
        st.dataframe(table, hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False), "summary.csv")

with t3:
    st.caption("Ultimate check of an RCC T-girder, as in Sheet1. Span and live loads follow the sidebar span.")
    q = st.columns(4)
    foot = q[0].number_input("Footpath width, each side (m)", value=1.25)
    road = q[1].number_input("Carriageway (m)", value=7.5)
    bw = q[2].number_input("Web width (mm)", value=400.0)
    bf = q[3].number_input("Flange width (mm)", value=2500.0)
    Df = q[0].number_input("Flange depth (mm)", value=250.0)
    dw = q[1].number_input("Web depth (mm)", value=1750.0)
    cover = q[2].number_input("Effective cover (mm)", value=150.0)
    fck = q[3].number_input("Concrete M (MPa)", value=30.0)
    fy = q[0].number_input("Steel Fe (MPa)", value=500.0)
    bar = q[1].number_input("Bar diameter (mm)", value=32.0)
    dfA = q[2].number_input("Distribution factor, Class A", value=0.32)
    dfR = q[3].number_input("Distribution factor, 70R", value=0.396)
    imp = q[0].number_input("Impact factor", value=1.12)
    ped = q[1].number_input("Pedestrian load (kN/m²)", value=5.0)
    dl = q[2].number_input("Girder self weight etc. (kN/m)", value=132.5)

    m = L**2 / 8
    dead = m * (dl*0.25*1.35 + 2*foot*0.25*25*0.5*1.35 + road*0.1*25*0.25*1.75)
    live = {}
    for v, (P, o) in VEHICLES.items():
        lanes, f = (2, dfA) if v.startswith("Class") else (1, dfR)
        live[v] = maximum(L, P, o, L/2, "BM", both)[0] * lanes * imp * f * 1.5
    design = dead + max(live.values()) + ped*2*foot*m*0.5*1.5
    d = dw + Df - cover
    xu = d * 0.0035 / (0.0035 + 0.04)
    fcd, fsd = 0.67*fck/1.5, fy/1.15
    C1 = fcd*bw*xu*0.81/1000
    C2 = fcd*(bf - bw)*Df/1000
    cap = (C1*(d - 0.416*xu) + C2*(d - Df/2)) / 1000
    ast = (C1 + C2)*1000/fsd
    k = st.columns(4)
    k[0].metric("Design BM", f"{design:,.0f} kN·m")
    k[1].metric("Moment capacity", f"{cap:,.0f} kN·m")
    k[2].metric("Steel area", f"{ast:,.0f} mm²")
    k[3].metric("Bars", f"{int(np.ceil(ast/(np.pi*bar**2/4)))}")
    (st.success if cap >= design else st.error)("Section is adequate" if cap >= design else "Section is NOT adequate")
