# ML-03-Classification — ECG Heartbeat (Decision Tree)

การจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ด้วย **Decision Tree Classifier** (Supervised Learning) เพื่อแยกประเภทจังหวะการเต้นของหัวใจจากข้อมูลอนุกรมเวลา 187 จุด พร้อมปรับค่า `max_depth` และประเมินประสิทธิภาพ

> **ผลลัพธ์บน MIT-BIH (5 คลาส):** Accuracy **95.45%** · Macro F1 **0.8056**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn">
</p>

**สารบัญ:** [ข้อมูล](#dataset) · [วิธีรัน](#run) · [ผลการทดลอง](#results) · [สรุป](#summary) · [โครงสร้างโปรเจกต์](#structure) · [อ้างอิง](#refs)

---

<a id="dataset"></a>

## ข้อมูลที่ใช้ทดลอง

| รายการ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูล** | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **ไฟล์สำหรับ MIT-BIH** | `mitbih_train.csv` และ `mitbih_test.csv` |
| **ไฟล์สำหรับ PTB (เสริม)** | `ptbdb_normal.csv` และ `ptbdb_abnormal.csv` |
| **ตำแหน่งวางไฟล์** | `ML-03-Classification/heartbeat-dataset/` |

---

<a id="run"></a>

## วิธีติดตั้งและรัน (Windows)

1. ติดตั้งไลบรารี

```powershell
python -m pip install -r requirements.txt
```

2. ดาวน์โหลดชุดข้อมูล แล้ววางไฟล์ตามตำแหน่งในหัวข้อ [ข้อมูลที่ใช้ทดลอง](#dataset)

3. รันโปรแกรม

```powershell
# ค่าเริ่มต้น: MIT-BIH พร้อมจูน max_depth อัตโนมัติ
python train_run.py

# ตัวเลือกเสริม: PTB (2 คลาส: Normal / Abnormal) ผลจะเขียนทับไฟล์ใน figures/ และ results/
python train_run.py --dataset ptb
```

---

<a id="results"></a>

## ผลการทดลอง

ผลในส่วนนี้มาจากชุดข้อมูล MIT-BIH

### 1. ผลการประเมินแบบจำลอง

**การตั้งค่าหลัก**

| พารามิเตอร์ | ค่า | ความหมาย |
| :--- | :--- | :--- |
| `criterion` | `"gini"` | เกณฑ์ในการแบ่งข้อมูล |
| `max_depth` | `None` | ไม่จำกัดความลึกของต้นไม้ |
| `class_weight` | `"balanced"` | ปรับสมดุลน้ำหนักแต่ละคลาส |

**Accuracy: 0.9545**

| แบบเฉลี่ย | Precision | Recall | F1-score |
| :--- | ---: | ---: | ---: |
| Weighted | 0.9543 | 0.9545 | 0.9544 |
| Macro | 0.8074 | 0.8040 | 0.8056 |

**คะแนนแยกตามคลาส (N, S, V, F, Q)**

<p align="center">
  <img src="results/classification_report.png" alt="Classification Report" width="80%">
</p>
<p align="center">
  <img src="figures/6_per_class_metrics.png" alt="Per-Class Metrics" width="80%">
</p>

### 2. การปรับแต่งค่า `max_depth`

| `max_depth` | Train Accuracy | Test Accuracy | Macro F1 |
| :---: | ---: | ---: | ---: |
| 5 | 0.7885 | 0.7811 | 0.5475 |
| 10 | 0.8940 | 0.8752 | 0.6587 |
| 15 | 0.9538 | 0.9201 | 0.7329 |
| 20 | 0.9790 | 0.9401 | 0.7690 |
| 25 | 0.9866 | 0.9455 | 0.7855 |
| 30 | 0.9906 | 0.9482 | 0.7954 |
| **None** | **1.0000** | **0.9545** | **0.8056** |

<p align="center">
  <img src="figures/2_tuning_depth_curve.png" alt="Tuning Depth Curve" width="80%">
</p>

### 3. แผนภาพวิเคราะห์ผล

**Confusion Matrix** (จำนวนจริงและสัดส่วน)

<p align="center">
  <img src="figures/3_confusion_matrix.png" alt="Confusion Matrix" width="90%">
</p>

**การกระจายจำนวนตัวอย่างแต่ละคลาส** (Train / Test)

<p align="center">
  <img src="figures/1_class_distribution.png" alt="Class Distribution" width="80%">
</p>

<details>
<summary><b>โครงสร้างต้นไม้ตัดสินใจ 2 ชั้นแรก</b></summary>
<br>
<p align="center">
  <img src="figures/4_decision_tree_structure.png" alt="Decision Tree Structure" width="100%">
</p>
</details>

<details>
<summary><b>ความสำคัญของจุดเวลาเทียบกับคลื่นหัวใจเฉลี่ย</b></summary>
<br>
<p align="center">
  <img src="figures/5_feature_importance.png" alt="Feature Importance" width="100%">
</p>
</details>

---

<a id="summary"></a>

## สรุปผลการทดลอง

**ประสิทธิภาพ**
- Decision Tree ที่ `max_depth=None` และ `class_weight="balanced"` ได้ Accuracy 95.45% และ Macro F1 0.8056
- ไม่จำเป็นต้องปรับมาตราส่วนข้อมูล (Feature Scaling)

**ข้อจำกัด**
- Train Accuracy เท่ากับ 1.0000 ขณะที่ Test Accuracy เท่ากับ 0.9545 บ่งชี้ถึง Overfitting
- ความแม่นยำในคลาสส่วนน้อยยังต่ำกว่าคลาสปกติ
- ค่า `max_depth` ถูกเลือกจาก Macro F1 บน Test set ผลที่รายงานจึงอาจสูงกว่าประสิทธิภาพกับข้อมูลใหม่

**แนวทางพัฒนาต่อ**
- เลือกค่าพารามิเตอร์ด้วย Validation set หรือ Cross-validation
- ลด Overfitting ด้วยการปรับ `min_samples_leaf` หรือ `ccp_alpha`
- ทดลองโมเดลแบบ Ensemble เช่น Random Forest และ XGBoost

---

<a id="structure"></a>

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── figures/                 # กราฟผลลัพธ์
├── heartbeat-dataset/       # โฟลเดอร์สำหรับวางไฟล์ข้อมูล
│   └── README.md
├── results/                 # ผลลัพธ์ตัวเลขและรูปตาราง
├── load_data.py             # โหลดข้อมูล MIT-BIH (รองรับ PTB)
├── preprocess.py            # ลบค่า NaN / Inf และตัวเลือก Scaling
├── decision_tree_model.py   # สร้างและจูนค่า max_depth
├── evaluation.py            # คำนวณ Metrics และ Confusion Matrix
├── plot_result.py           # สร้างกราฟและรูปตาราง PNG
├── train_run.py             # ไฟล์หลักสำหรับรันการทดลอง
├── requirements.txt         # รายการไลบรารี
└── README.md
```

---

<a id="refs"></a>

## แหล่งอ้างอิง

- [Kaggle: ECG Heartbeat Categorization Dataset — Shayan Fazeli](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- M. Kachuee, S. Fazeli, and M. Sarrafzadeh, *ECG Heartbeat Classification: A Deep Transferable Representation*, IEEE ICHI, 2018.
- [Scikit-learn Documentation: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
