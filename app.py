%%writefile app.py
import streamlit as st
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw
from core_engine import PhotonicsCureEngine

# 1. ตั้งค่าหน้าเว็บ (อัปเดตชื่อเป็น Photonics ทั้งหมด)
st.set_page_config(
    page_title="Photonics Quantum Drug Discovery Platform",
    page_icon="🧬",
    layout="wide"
)

# 2. ระบบยืนยันตัวตน B2B Portal (รหัสทดสอบ: quantum2026)
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔐 Photonics™ Quantum Enterprise Portal")
    st.caption("Photonics Quantum Intelligence for Precision Cures | NIST PQC Ready")
    pwd = st.text_input("กรุณาใส่รหัสผ่านองค์กร (Demo Password: quantum2026):", type="password")
    if st.button("เข้าสู่ระบบ", type="primary"):
        if pwd == "quantum2026":
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("รหัสผ่านไม่ถูกต้อง")
    st.stop()

engine = PhotonicsCureEngine(platform="SLOS")

# 3. ฐานข้อมูลกลุ่มโรคเป้าหมาย (Target Diseases)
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
    "กำหนดโครงสร้าง SMILES เอง (Custom Target)": {
        "drug_name": "Custom Reference Lead",
        "smiles": "",
        "target_protein": "Custom Protein Target"
    }
}

# 4. แถบเมนูด้านซ้าย (Sidebar)
with st.sidebar:
    st.title("⚙️ การตั้งค่าฮาร์ดแวร์ควอนตัม")
    hw_mode = st.radio(
        "เลือกหน่วยประมวลผล:",
        [
            "Local SLOS Simulator (อุดมคติ / รวดเร็ว)",
            "Photonics Chip Noisy Profile (จำลองสัญญาณรบกวน)",
            "Quandela Cloud (sim:altair)"
        ]
    )
    st.markdown("---")
    st.subheader("🎯 เลือกกลุ่มโรคเป้าหมาย (Target Disease)")
    selected_disease = st.selectbox("กลุ่มเป้าหมายโรค:", list(DISEASE_TARGETS_DB.keys()), index=0)
    target_info = DISEASE_TARGETS_DB[selected_disease]
    st.info(f"**โปรตีนเป้าหมาย:**\n{target_info['target_protein']}")

    st.markdown("---")
    if st.button("ออกจากระบบ"):
        st.session_state.authenticated = False
        st.rerun()

# 5. ส่วนแสดงผลหลักบนหน้าเว็บ (Main Screen)
st.title("🧬 Photonics Quantum Drug Discovery Platform")
st.markdown("แพลตฟอร์มคัดกรองสารตั้งต้นยาใหม่ด้วยวงจรประมวลผลแสงเชิงควอนตัม (Photonics Quantum Kernel & VQE)")
st.divider()

col1, col2 = st.columns([1, 1.3])

# --- คอลัมน์ซ้าย: โมเลกุลยาอ้างอิง ---
with col1:
    st.subheader("1. โมเลกุลยาอ้างอิง (Target Lead)")
    default_name = target_info["drug_name"]
    default_smiles = target_info["smiles"] if target_info["smiles"] else "CC(=O)OC1=CC=CC=C1C(=O)O"

    ref_name = st.text_input("ชื่อยาต้นแบบ:", value=default_name)
    ref_smiles = st.text_input("โครงสร้าง SMILES:", value=default_smiles)

    mol = Chem.MolFromSmiles(ref_smiles)
    if mol:
        st.image(Draw.MolToImage(mol, size=(280, 180)), caption=f"เป้าหมาย: {target_info['target_protein']}")
    else:
        st.error("รูปแบบ SMILES ไม่ถูกต้อง กรุณาตรวจสอบอีกครั้ง")

# --- คอลัมน์ขวา: คลังสารผู้ท้าชิง (อัปโหลด + ดาวน์โหลดไฟล์ตัวอย่าง CSV) ---
with col2:
    st.subheader("2. คลังสารผู้ท้าชิง (Candidate Library)")
    
    # ช่องอัปโหลดไฟล์ CSV
    uploaded_file = st.file_uploader("อัปโหลดไฟล์ CSV (คอลัมน์ Name และ SMILES)", type=["csv"])

    # ปุ่มดาวน์โหลดไฟล์ตัวอย่าง CSV อยู่ใต้ช่องอัปโหลดทันที
    sample_csv_content = (
        "Name,SMILES\n"
        "Salicylamide,C1=CC=C(C(=C1)C(=O)N)O\n"
        "Ibuprofen,CC(C)CC1=CC=C(C=C1)C(C)C(=O)O\n"
        "Paracetamol,CC(=O)NC1=CC=C(C=C1)O\n"
        "Methyl Salicylate,COC(=O)C1=CC=CC=C1O\n"
        "Naproxen,CC(C1=CC2=C(C=C1)C=C(C=C2)OC)C(=O)O\n"
        "Curcumin,COC1=C(C=CC(=C1)/C=C/C(=O)CC(=O)/C=C/C2=CC(=C(C=C2)O)OC)O\n"
        "Andrographolide,CC12CCC(C(C1CCC(=C)C2CC=C3C(COC3=O)O)(C)CO)O\n"
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 ดาวน์โหลดไฟล์ตัวอย่าง CSV (คอลัมน์ Name และ SMILES)",
        data=sample_csv_content,
        file_name="photonics_sample_candidates.csv",
        mime="text/csv",
        use_container_width=True
    )

    # อ่านข้อมูลจากไฟล์ที่อัปโหลด หรือแสดงรายการเริ่มต้น
    if uploaded_file is not None:
        try:
            df_candidates = pd.read_csv(uploaded_file)
            if "Name" not in df_candidates.columns or "SMILES" not in df_candidates.columns:
                st.error("⚠️ ไฟล์ CSV ต้องมีชื่อคอลัมน์ 'Name' และ 'SMILES' ตรงตามรูปแบบตัวอย่าง")
                st.stop()
        except Exception as e:
            st.error(f"ไม่สามารถอ่านไฟล์ CSV ได้: {e}")
            st.stop()
    else:
        df_candidates = pd.DataFrame([
            {"Name": "Salicylamide", "SMILES": "C1=CC=C(C(=C1)C(=O)N)O"},
            {"Name": "Ibuprofen", "SMILES": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"},
            {"Name": "Paracetamol", "SMILES": "CC(=O)NC1=CC=C(C=C1)O"},
            {"Name": "Methyl Salicylate", "SMILES": "COC(=O)C1=CC=CC=C1O"}
        ])

    df_input = st.data_editor(df_candidates, num_rows="dynamic", use_container_width=True)

st.divider()

# 6. ปุ่มรันการคัดกรองสารตั้งต้น + ประเมินความปลอดภัย ADMET
if st.button("🚀 เริ่มการคัดกรองด้วย Photonics Quantum AI", type="primary", use_container_width=True):
    candidates_list = [
        {"name": row["Name"], "smiles": row["SMILES"]}
        for _, row in df_input.iterrows()
        if pd.notna(row["Name"]) and pd.notna(row["SMILES"])
    ]
    
    with st.spinner("กำลังส่งโฟตอนเข้าสู่วงจร Interferometer เพื่อคำนวณ Quantum Fidelity..."):
        ranked = engine.stage2_lead_screening(ref_smiles, candidates_list)

        full_report = []
        for item in ranked:
            admet = engine.stage3_admet_toxicity(item["smiles"])
            full_report.append({
                "สารตั้งต้น (Compound)": item["name"],
                "Quantum Score": item["quantum_score"],
                "Est. Docking (kcal/mol)": item["docking_kcal_mol"],
                "QED Drug-Likeness": admet["qed_druglikeness"],
                "ผลประเมินความปลอดภัย (ADMET)": admet["assessment"]
            })

        df_out = pd.DataFrame(full_report)
        st.success("✅ ประมวลผล Photonics Quantum Screening เสร็จสมบูรณ์!")
        st.dataframe(df_out, use_container_width=True)
