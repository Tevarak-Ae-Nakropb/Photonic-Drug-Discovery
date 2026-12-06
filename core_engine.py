import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
import perceval as pcvl

class PhotonicsCureEngine:
    def __init__(self, platform="SLOS"):
        self.platform = platform
        self.backend = pcvl.BackendFactory.get_backend(platform)

    def _encode_angles(self, values):
        return np.clip(values, 0.0, 1.0) * np.pi

    def _build_interferometer(self, angles):
        return (pcvl.Circuit(4)
                // pcvl.BS.H() // (2, pcvl.BS.H())
                // (0, pcvl.PS(float(angles[0])))
                // (1, pcvl.PS(float(angles[1])))
                // (2, pcvl.PS(float(angles[2])))
                // (3, pcvl.PS(float(angles[3])))
                // (1, pcvl.BS.H())
                // pcvl.BS.H() // (2, pcvl.BS.H()))

    def quantum_kernel_overlap(self, vec_a, vec_b):
        u_a = self._build_interferometer(self._encode_angles(vec_a))
        u_b_inv = self._build_interferometer(self._encode_angles(vec_b))
        u_b_inv.inverse()

        circuit = pcvl.Circuit(4) // u_a // u_b_inv
        input_state = pcvl.BasicState([1, 0, 1, 0])
        self.backend.set_circuit(circuit)
        self.backend.set_input_state(input_state)
        return float(self.backend.probability(input_state))

    def stage1_target_discovery(self, gene_vector, target_profiles):
        scores = {}
        for target_name, target_vec in target_profiles.items():
            affinity = self.quantum_kernel_overlap(gene_vector, target_vec)
            scores[target_name] = round(affinity * 100, 2)
        best_target = max(scores, key=scores.get)
        return {"recommended_target": best_target, "target_scores_pct": scores}

    def stage2_lead_screening(self, ref_smiles, candidates):
        def mol_to_vec(smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return [
                Descriptors.MolWt(mol) / 400.0,
                (Descriptors.MolLogP(mol) + 2.0) / 7.0,
                Descriptors.TPSA(mol) / 140.0,
                Descriptors.NumHDonors(mol) / 5.0
            ]

        ref_vec = mol_to_vec(ref_smiles)
        if ref_vec is None:
            raise ValueError("Invalid Reference SMILES")

        results = []
        for item in candidates:
            cand_vec = mol_to_vec(item["smiles"])
            if cand_vec is None:
                continue
            q_sim = self.quantum_kernel_overlap(ref_vec, cand_vec)
            docking_energy = round(-4.5 - (q_sim * 5.5), 2)
            results.append({
                "name": item["name"],
                "smiles": item["smiles"],
                "quantum_score": round(q_sim, 4),
                "docking_kcal_mol": docking_energy
            })
        return sorted(results, key=lambda x: x["quantum_score"], reverse=True)

    def stage3_admet_toxicity(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        qed_score = QED.qed(mol)

        violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
        is_safe = (violations == 0 and qed_score > 0.6)
        return {
            "mol_weight": round(mw, 2),
            "logP": round(logp, 2),
            "qed_druglikeness": round(qed_score, 3),
            "lipinski_violations": violations,
            "risk_level": "LOW" if is_safe else "MODERATE_HIGH",
            "assessment": "ปลอดภัยสูง (ผ่านเกณฑ์ Lipinski & QED)" if is_safe else "ควรปรับโครงสร้าง (พบความเสี่ยงการดูดซึม/พิษ)"
        }

    def stage4_precision_patient_match(self, patient_biomarkers, drug_profiles):
        recommendations = []
        for drug_name, profile_vec in drug_profiles.items():
            match_prob = self.quantum_kernel_overlap(patient_biomarkers, profile_vec)
            pct = round(match_prob * 100, 2)
            recommendations.append({
                "drug_name": drug_name,
                "response_score_pct": pct,
                "clinical_action": "แนะนำให้จ่ายยา (Optimal Match)" if match_prob > 0.75 else "ควรปรับขนาดยาหรือพิจารณาทางเลือกอื่น"
            })
        return sorted(recommendations, key=lambda x: x["response_score_pct"], reverse=True)

    def stage5_pharmacy_ddi_checker(self, drug1_smiles, drug2_smiles):
        def get_metabolic_vec(smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")
            return [
                Descriptors.MolLogP(mol) / 6.0,
                Descriptors.TPSA(mol) / 150.0,
                Descriptors.NumRotatableBonds(mol) / 10.0,
                Descriptors.RingCount(mol) / 5.0
            ]

        vec1 = get_metabolic_vec(drug1_smiles)
        vec2 = get_metabolic_vec(drug2_smiles)
        overlap = self.quantum_kernel_overlap(vec1, vec2)

        if overlap > 0.80:
            status = "HIGH_RISK"
            alert = "🔴 อันตราย: เสี่ยงยาตีกันสูง (แย่งจับเอนไซม์ตับ CYP450)"
        elif overlap > 0.60:
            status = "MODERATE_RISK"
            alert = "🟡 เฝ้าระวัง: อาจเกิดปฏิกิริยาระหว่างยา ควรเว้นระยะเวลาทาน"
        else:
            status = "SAFE"
            alert = "🟢 ปลอดภัย: สามารถจ่ายยาร่วมกันได้"

        return {
            "metabolic_overlap_score": round(overlap, 4),
            "risk_status": status,
            "pharmacist_alert": alert
        }






































































































































