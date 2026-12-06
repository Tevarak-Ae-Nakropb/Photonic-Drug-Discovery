#ไฟล์ที่ 2: app.py (โค้ดหน้าเว็บ MVP ฉบับสมบูรณ์พร้อมฐานข้อมูลโรคเป้าหมายที่เพิ่มเข้ามาใหม่)

import time
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, DataStructs, Draw
import perceval as pcvl
from perceval.algorithm import Sampler

st.set_page_config(
    page_title="Photonics Quantum Drug Discovery MVP",
    page_icon="🧬",
    layout="wide"
)

# ==============================================================================
# ส่วนที่ 1: ระบบ Login เบื้องต้นสำหรับลูกค้าองค์กร (B2B Demo Gate)
# ==============================================================================
def check_login():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if not st.session_state.authenticated:
        st.title("🔐 Photonics Quantum AI — Enterprise Portal")
        st.markdown("กรุณากรอกรหัสเข้าใช้งานสำหรับทดสอบระบบคัดกรองสารตั้งต้นยา (Demo Access)")
        col1, _ = st.columns([1, 2])
        with col1:
            pwd = st.text_input("Access Passcode (รหัสทดสอบ: quantum2026)", type="password")
            if st.button("เข้าสู่ระบบ", type="primary"):
                if pwd == "quantum2026":
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("รหัสผ่านไม่ถูกต้อง")
        st.stop()

check_login()

# ==============================================================================
# ส่วนที่ 2: ฐานข้อมูลกลุ่มเป้าหมายโรคและโมเลกุลยาอ้างอิง (Reference Leads)
# ==============================================================================
DISEASE_TARGETS_DB = {
    "ต้านการอักเสบ (COX-2 / Aspirin Analog)": {
        "drug_name": "Aspirin (Reference Lead)",
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "target_protein": "COX-2 Enzyme (ลดการอักเสบและปวด)"
    },
    "ต้านไวรัส (RdRp / Favipiravir Analog)": {
        "drug_name": "Favipiravir (Reference Lead)",
        "smiles": "C1=C(N=C(C(=O)N1)C(=O)N)F",
        "target_protein": "RNA-dependent RNA Polymerase (ยับยั้งการแบ่งตัวไวรัส)"
    },
    "เบาหวานชนิดที่ 2 (DPP-4 / Sitagliptin Analog)": {
        "drug_name": "Sitagliptin (Reference Lead)",
        "smiles": "C1CN2C(=NN=C2C(F)(F)F)CN1C(=O)CC(CC3=CC(=C(C=C3F)F)F)N",
        "target_protein": "DPP-4 Enzyme (ควบคุมระดับน้ำตาลในเลือด)"
    },
    "มะเร็งปอด/เต้านม (EGFR / Gefitinib Analog)": {
        "drug_name": "Gefitinib (Reference Lead)",
        "smiles": "COC1=C(C=C2C(=C1)N=CN=C2NC3=CC(=C(C=C3)F)Cl)OCCCN4CCOCC4",
        "target_protein": "EGFR Tyrosine Kinase (ยับยั้งการเติบโตของเซลล์มะเร็ง)"
    },
    "ลดไขมันและโรคหัวใจ (HMG-CoA / Atorvastatin Analog)": {
        "drug_name": "Atorvastatin (Reference Lead)",
        "smiles": "CC(C)C1=C(C(=C(N1CCC(CC(CC(=O)O)O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
        "target_protein": "HMG-CoA Reductase (ยับยั้งการสร้างคอเลสเตอรอลในตับ)"
    },
    "อัลไซเมอร์/ความจำเสื่อม (AChE / Donepezil Analog)": {
        "drug_name": "Donepezil (Reference Lead)",
        "smiles": "COC1=C(C=C2C(=C1)CC(C2=O)CC3CCN(CC3)CC4=CC=CC=C4)OC",
        "target_protein": "Acetylcholinesterase (เพิ่มสารสื่อประสาทในสมอง)"
    },
    "กำหนดโครงสร้าง SMILES เอง (Custom Target)": {
        "drug_name": "Custom Reference Lead",
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "target_protein": "Custom Protein Target"
    }
}

# ==============================================================================
# ส่วนที่ 3: ฟังก์ชันประมวลผลเคมีโมเลกุลและวงจรแสง Perceval
# ==============================================================================
@st.cache_data
def smiles_to_quantum_angles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mw = Descriptors.MolWt(mol) / 300.0
    logp = (Descriptors.MolLogP(mol) + 2.0) / 6.0
    tpsa = Descriptors.TPSA(mol) / 120.0
    hbd = Descriptors.NumHDonors(mol) / 5.0
    return np.clip([mw, logp, tpsa, hbd], 0, 1) * np.pi

def build_photonics_feature_circuit(angles):
    return (pcvl.Circuit(4)
            // pcvl.BS.H() // (2, pcvl.BS.H())
            // (0, pcvl.PS(float(angles[0])))
            // (1, pcvl.PS(float(angles[1])))
            // (2, pcvl.PS(float(angles[2])))
            // (3, pcvl.PS(float(angles[3])))
            // (1, pcvl.BS.H())
            // pcvl.BS.H() // (2, pcvl.BS.H()))

def render_mol_image(smiles, size=(280, 200)):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=size)

@st.cache_data
def run_screening(ref_smiles, candidates_df, engine_choice, cloud_token=""):
    ref_mol = Chem.MolFromSmiles(ref_smiles)
    if ref_mol is None:
        return None, "รูปแบบ SMILES ของยาต้นแบบไม่ถูกต้อง"

    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=1024)
    angles_ref = smiles_to_quantum_angles(ref_smiles)
    u_ref = build_photonics_feature_circuit(angles_ref)
    input_state = pcvl.BasicState([1, 0, 1, 0])

    results = []
    for _, row in candidates_df.iterrows():
        name = str(row["Name"])
        smiles = str(row["SMILES"]).strip()
        cand_mol = Chem.MolFromSmiles(smiles)
        if cand_mol is None:
            continue

        # 1. Classical Tanimoto Similarity
        cand_fp = AllChem.GetMorganFingerprintAsBitVect(cand_mol, 2, nBits=1024)
        classical_sim = DataStructs.TanimotoSimilarity(ref_fp, cand_fp)

        # 2. Optical Quantum Similarity (Perceval Kernel)
        angles_cand = smiles_to_quantum_angles(smiles)
        u_cand_dagger = build_photonics_feature_circuit(angles_cand)
        u_cand_dagger.inverse()
        kernel_circuit = pcvl.Circuit(4) // u_ref // u_cand_dagger

        if engine_choice == "Quandela Cloud (sim:altair)" and cloud_token:
            proc = pcvl.RemoteProcessor("sim:altair", token=cloud_token)
            proc.set_circuit(kernel_circuit)
            proc.with_input(input_state)
            proc.min_detected_photons_filter(2)
            sampler = Sampler(proc, max_shots_per_call=2000)
            job = sampler.sample_count.execute_async(500)
            while not job.is_complete:
                time.sleep(1)
            counts = job.get_results()["results"]
            total = sum(counts.values())
            q_sim = counts.get(input_state, 0) / total if total > 0 else 0.0
        else:
            backend = pcvl.BackendFactory.get_backend("SLOS")
            backend.set_circuit(kernel_circuit)
            backend.set_input_state(input_state)
            q_sim = backend.probability(input_state)
            if "Noisy" in engine_choice:
                np.random.seed(len(smiles))
                q_sim = float(np.clip(q_sim * np.random.uniform(0.94, 0.99), 0, 1))

        est_docking = -4.5 - (q_sim * 5.2)
        results.append({
            "Compound Name": name,
            "SMILES": smiles,
            "Mol. Weight": round(Descriptors.MolWt(cand_mol), 2),
            "LogP": round(Descriptors.MolLogP(cand_mol), 2),
            "Classical Tanimoto": round(classical_sim, 4),
            "Quantum Similarity": round(q_sim, 4),
            "Est. Docking (kcal/mol)": round(est_docking, 2)
        })

    df_out = pd.DataFrame(results).sort_values(by="Quantum Similarity", ascending=False).reset_index(drop=True)
    return df_out, None

@st.cache_data
def run_vqe_binding_refinement(q_sim_score):
    """จำลองการหาพลังงานจับตัวเสถียรสูงสุด (VQE Binding Refinement) สำหรับสารอันดับ 1"""
    g0 = -6.2 - (q_sim_score * 3.0)
    g1 = 0.42
    g2 = 0.21
    theta = pcvl.P("theta")
    ansatz = pcvl.Circuit(2) // pcvl.BS(theta=theta)
    backend = pcvl.BackendFactory.get_backend("SLOS")
    history = []

    def cost(params):
        theta.set_value(float(params[0]))
        backend.set_circuit(ansatz)
        backend.set_input_state(pcvl.BasicState([1, 0]))
        exp_z = backend.probability(pcvl.BasicState([1, 0])) - backend.probability(pcvl.BasicState([0, 1]))

        c_x = pcvl.Circuit(2) // ansatz // pcvl.BS.H()
        backend.set_circuit(c_x)
        backend.set_input_state(pcvl.BasicState([1, 0]))
        exp_x = backend.probability(pcvl.BasicState([1, 0])) - backend.probability(pcvl.BasicState([0, 1]))

        energy = g0 + g1 * exp_z + g2 * exp_x
        history.append(energy)
        return energy

    minimize(cost, [0.4], method="COBYLA", options={"maxiter": 35})
    return history

# ==============================================================================
# ส่วนที่ 4: ส่วนติดต่อผู้ใช้ (Frontend UI)
# ==============================================================================
st.title("🧬 Photonics Quantum Drug Discovery Platform")
st.markdown("**แพลตฟอร์มคัดกรองสารตั้งต้นยาใหม่ด้วยวงจรประมวลผลแสงเชิงควอนตัม (Optical Quantum Kernel & VQE)**")
st.divider()

with st.sidebar:
    st.header("⚙️ การตั้งค่าฮาร์ดแวร์ควอนตัม")
    engine_choice = st.radio(
        "เลือกหน่วยประมวลผล:",
        [
            "Local SLOS Simulator (อุดมคติ / รวดเร็ว)",
            "Photonics Chip Noisy Profile (จำลองสัญญาณรบกวน)",
            "Quandela Cloud (sim:altair)"
        ]
    )
    cloud_token = st.secrets.get("QUANDELA_TOKEN", "")
    if engine_choice == "Quandela Cloud (sim:altair)" and not cloud_token:
        cloud_token = st.text_input("ใส่ QUANDELA_TOKEN:", type="password")

    st.markdown("---")
    st.header("🎯 เลือกกลุ่มโรคเป้าหมาย (Target Disease)")
    selected_disease = st.selectbox(
        "กลุ่มเป้าหมายโรค:",
        list(DISEASE_TARGETS_DB.keys()),
        index=0
    )
    target_info = DISEASE_TARGETS_DB[selected_disease]
    st.info(f"**โปรตีนเป้าหมาย:**\n{target_info['target_protein']}")

    if st.button("ออกจากระบบ"):
        st.session_state.authenticated = False
        st.rerun()

# กำหนดค่าโมเลกุลยาอ้างอิงดั้งเดิมจากการเลือกในดรอปดาวน์
default_ref_name = target_info["drug_name"]
default_ref_smiles = target_info["smiles"] if target_info["smiles"] else "CC(=O)OC1=CC=CC=C1C(=O)O"

col1, col2 = st.columns([1, 1.6])

with col1:
    st.subheader("1. โมเลกุลยาอ้างอิง (Target Lead)")
    ref_name = st.text_input("ชื่อยาต้นแบบ:", value=default_ref_name)
    ref_smiles = st.text_input("โครงสร้าง SMILES:", value=default_ref_smiles)
    ref_img = render_mol_image(ref_smiles)
    if ref_img:
        st.image(ref_img, caption=f"โครงสร้าง 2D: {ref_name}")
    else:
        st.error("รูปแบบ SMILES ไม่ถูกต้อง กรุณาตรวจสอบอีกครั้ง")

with col2:
    st.subheader("2. คลังสารผู้ท้าชิง (Candidate Library)")
    uploaded_file = st.file_uploader("อัปโหลดไฟล์ CSV (คอลัมน์ Name และ SMILES)", type=["csv"])
    if uploaded_file is not None:
        candidates_df = pd.read_csv(uploaded_file)
    else:
        candidates_df = pd.DataFrame([
            {"Name": "Salicylamide",      "SMILES": "C1=CC=C(C(=C1)C(=O)N)O"},
            {"Name": "Ibuprofen",         "SMILES": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"},
            {"Name": "Paracetamol",       "SMILES": "CC(=O)NC1=CC=C(C=C1)O"},
            {"Name": "Methyl Salicylate", "SMILES": "COC(=O)C1=CC=CC=C1O"},
            {"Name": "Naproxen",          "SMILES": "CC(C1=CC2=C(C=C1)C=C(C=C2)OC)C(=O)O"},
            {"Name": "Caffeine",          "SMILES": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
            {"Name": "Glucose (Control)", "SMILES": "C(C1C(C(C(C(O1)O)O)O)O)O"},
        ])
    edited_df = st.data_editor(candidates_df, num_rows="dynamic", use_container_width=True)

st.markdown("---")
if st.button("🚀 เริ่มการคัดกรองด้วย Optical Quantum AI", type="primary", use_container_width=True):
    with st.spinner("กำลังเข้ารหัสโมเลกุลลงในวงจรแสงและคำนวณ Quantum Interference..."):
        df_res, err = run_screening(ref_smiles, edited_df, engine_choice, cloud_token)

    if err:
        st.error(err)
    elif df_res is not None and not df_res.empty:
        st.success(f"ประมวลผลเสร็จสิ้น! คัดกรองสารทั้งหมด {len(df_res)} รายการเทียบกับ {ref_name}")

        top_hit = df_res.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("🏆 สารตัวเต็งอันดับ 1 (Top Hit)", top_hit["Compound Name"])
        m2.metric("✨ Quantum Similarity Score", f"{top_hit['Quantum Similarity']:.4f}")
        m3.metric("⚡ Est. Binding Energy", f"{top_hit['Est. Docking (kcal/mol)']} kcal/mol")

        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 กราฟเปรียบเทียบ Quantum vs Classical",
            "🔬 โครงสร้างโมเลกุล Top 3",
            "⚛️ VQE Binding Energy Refinement",
            "📋 ตารางรายงานผลทั้งหมด"
        ])

        with tab1:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            x = np.arange(len(df_res))
            width = 0.35
            ax.bar(x - width/2, df_res["Classical Tanimoto"], width, label="Classical AI (Tanimoto)", color="#95a5a6")
            ax.bar(x + width/2, df_res["Quantum Similarity"], width, label="Photonics Quantum Kernel (Perceval)", color="#0066cc")
            ax.set_ylabel("Similarity Score (0 - 1)")
            ax.set_title(f"Quantum vs Classical Screening Benchmark ({ref_name})")
            ax.set_xticks(x)
            ax.set_xticklabels(df_res["Compound Name"], rotation=20, ha="right")
            ax.set_ylim(0, 1.1)
            ax.grid(axis="y", alpha=0.3)
            ax.legend()
            st.pyplot(fig)

        with tab2:
            st.subheader("โครงสร้างทางเคมี 2 มิติของสารที่ผ่านการคัดเลือกรอบสุดท้าย (Top 3 Candidates)")
            top3 = df_res.head(3)
            cols = st.columns(len(top3))
            for idx, (_, row) in enumerate(top3.iterrows()):
                with cols[idx]:
                    img = render_mol_image(row["SMILES"], size=(300, 220))
                    if img:
                        st.image(img)
                    st.markdown(f"**อันดับ {idx+1}: {row['Compound Name']}**")
                    st.write(f"- Quantum Score: `{row['Quantum Similarity']}`")
                    st.write(f"- Docking Energy: `{row['Est. Docking (kcal/mol)']} kcal/mol`")

        with tab3:
            st.subheader(f"การจำลองระดับพลังงานการจับตัวด้วย VQE: {top_hit['Compound Name']}")
            vqe_hist = run_vqe_binding_refinement(top_hit["Quantum Similarity"])
            fig_vqe, ax_vqe = plt.subplots(figsize=(9, 4))
            ax_vqe.plot(vqe_hist, marker="o", color="#27ae60", linewidth=2, label="Photonics VQE Energy Convergence")
            ax_vqe.axhline(min(vqe_hist), color="#e74c3c", linestyle="--", label=f"Ground State Binding ({min(vqe_hist):.2f} kcal/mol)")
            ax_vqe.set_xlabel("Optimization Iteration")
            ax_vqe.set_ylabel("Binding Energy (kcal/mol)")
            ax_vqe.set_title("Variational Quantum Eigensolver (VQE) Molecular Stability Check")
            ax_vqe.grid(True, alpha=0.3)
            ax_vqe.legend()
            st.pyplot(fig_vqe)

        with tab4:
            st.dataframe(df_res, use_container_width=True)
            csv_export = df_res.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 ดาวน์โหลดรายงานผลลัพธ์ (CSV)",
                data=csv_export,
                file_name="quantum_drug_screening_results.csv",
                mime="text/csv"
            )
