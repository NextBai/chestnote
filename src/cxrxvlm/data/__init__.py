"""CXRxVLM v2 資料管線 (藍圖: docs/blueprints/cxrxvlm-v2.mmd §5)。

v2 雙層架構資料最大化使用:
  - vinbigdata 12k 有ann → Gate 訓練 (verify_rad_dino_gate.py / train_gate.py 直接讀 train.csv)
  - vinbigdata 8489 無ann → Phase 2 GRG SFT negative 加權 0.7
  - padchest_gr 8k abnormal + 2304 normal → Phase 2 GRG SFT 核心
  - mimic 19956 abnormal + 44630 normal → Phase 2 GRG SFT 語言補充 + 大量 negative
  - vindrcxr / xbench → size-stratified + cross-domain eval (尚未實作, YAGNI 延後)

Phase 1 (Gate + GRG 推論) 直接讀 vinbigdata train.csv, 不需 dataset 模組。
Phase 2 (GRG SFT) 用 VinDrGroundedDataset + CureGRGCollate (R25 預先 decode+resize)。

歷史模組 (Path A 訓練使用, v2 不引用) 已於 2026-07-27 commit e8ab107 移除:
  - cxrxvlm.models.* (RadDinoEncoder wrapper)
  - cxrxvlm.eval.size_stratified
  - cxrxvlm.data.grounded_collate (Phase 4 MAIRA-2 collate)
  - scripts/_archive/* (Phase 1-4 廢棄代碼)
"""
