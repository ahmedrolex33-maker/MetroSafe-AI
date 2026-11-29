# METROSAFE AI MASTER REGISTRY (V3.0 HIGH-PRECISION — 6 AUDITED MODULES)

Updated: 2026-11-29T18:21:17.008532+00:00
Architecture: Unified 6-Module Orchestrator with Shared Perception (`yolo11s.pt` & `yolo11n-pose.pt`), Unified Person Quality Filter (`conf>=0.50`, `area>=1.5%`, `height>=60px`), Cross-Module Deduplication, and Strict 11-Field Unified Event Schema (100% Backend/FastAPI Backward-Compatible).

| # | Module | Version | Status | Runtime Class | Official File | High-Precision Operating Point / Key Guards | Code SHA-256 (16) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Fire & Smoke Detection | V3.0_HIGH_PRECISION | AUDITED / READY | `FireDetector` | `code/MetroSafe_FireSmoke_Final.py` + `code/MetroSafe_Runtime.py` | ONNX (`fire_smoke_v3.onnx`), Fire>=0.45, Smoke>=0.50 + Dynamic Motion Gate (>=2.8), Confirm 2.5s | `00b7e705da765444` / `e4af773ec3ec8955` |
| 2 | Fall & Possible Fainting | V3.0_HIGH_PRECISION | AUDITED / READY | `FallDetector` | `code/MetroSafe_Runtime.py` (`FallStateV2_4`) | Shared `yolo11n-pose.pt`, Person Quality Filter, Full-Body (Knees/Ankles) + 35% Height-Collapse Gate, Confirm 2.0s | `e4af773ec3ec8955` |
| 3 | Abandoned Luggage | V3.0_HIGH_PRECISION | AUDITED / READY | `AbandonedLuggageDetector` | `code/MetroSafe_AbandonedLuggage_V1_FINAL.py` | Shared `yolo11s.pt`, Person>=0.45, Bag>=0.35, `AbandonedBagStateV1_7`, Passerby Pause | `37a7f0e483ac1515` |
| 4 | Crowd Analytics Engine | V3.0_HIGH_PRECISION | AUDITED / READY | `CrowdAnalyticsEngine` | `code/MetroSafe_CrowdAnalytics_V1_FINAL.py` | Shared `yolo11s.pt`, Person Quality Filter (`conf>=0.50`), Hysteresis>=35px, Capacity 280 | `78a65f9607375850` |
| 5 | Physical Altercation | V3.0_HIGH_PRECISION | AUDITED / READY | `AltercationDetector` | `code/MetroSafe_Altercation_V1_FINAL.py` | Shared `yolo11n-pose.pt` (`conf>=0.50` + Area Filter) + `R(2+1)D-18`, Threshold>=0.62, 3-Clip, ClosePair>=50% | `47b0b49922beaa5f` |
| 6 | Harassment & Behavioral Anomaly | V3.0_HIGH_PRECISION | AUDITED / READY | `AnomalyHarassmentDetector` | `code/MetroSafe_AnomalyHarassment_V1_FINAL.py` | Shared `yolo11n-pose.pt` (`conf>=0.50` + Area Filter), 0.5s Stride Pacing (>0.06), Loitering 60s, Score>=0.72 | `1203cf7b6fcea89d` |
