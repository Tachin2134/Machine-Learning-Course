# ML-03-Classification — ECG Heartbeat (Decision Tree)

การจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ด้วยอัลกอริทึม **Decision Tree Classifier** (Supervised Learning) เพื่อแยกประเภทจังหวะการเต้นของหัวใจจากข้อมูลอนุกรมเวลา 187 จุด พร้อมการปรับแต่งค่า `max_depth` และการประเมินประสิทธิภาพ

---

## ข้อมูลที่ใช้ทดลอง

- **ลิงก์ดาวน์โหลด:** [Kaggle — ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- **ไฟล์ที่ต้องใช้:** `mitbih_train.csv` และ `mitbih_test.csv`
- **ตำแหน่งวางไฟล์:** `ML-03-Classification/heartbeat-dataset/`

---

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── figures/                   # กราฟผลลัพธ์ (6 รูป)
├── heartbeat-dataset/         # โฟลเดอร์สำหรับวางไฟล์ CSV
│   └── README.md              # คำแนะนำลิงก์ดาวน์โหลดชุดข้อมูล
├── results/                   # ผลลัพธ์ตัวเลขและรูปตาราง (.csv / .json / .png)
├── load_data.py               # โหลดข้อมูล MIT-BIH (รองรับ PTB)
├── preprocess.py              # ลบค่า NaN / Inf และตัวเลือก Scaling
├── decision_tree_model.py     # สร้างและจูนค่า max_depth ของ Decision Tree
├── evaluation.py              # คำนวณ Metrics และ Confusion Matrix
├── plot_result.py             # สร้างกราฟ 6 รูป และแปลงผลลัพธ์เป็นรูปตาราง PNG
├── train_run.py               # ไฟล์หลักสำหรับรันการทดลองทั้งหมด
├── requirements.txt           # รายการไลบรารีที่จำเป็น
└── README.md                  # เอกสารสรุปโปรเจกต์
```

---

## ผลการทดลอง

### 1. ประสิทธิภาพแบบจำลอง (`criterion="gini"`, `max_depth=None`, `class_weight="balanced"`)

| ตัวชี้วัด | ค่าที่ได้ |
| :--- | ---: |
| **Accuracy** | **0.9545** |
| **Precision (Weighted)** | 0.9543 |
| **Recall (Weighted)** | **0.9545** |
| **F1-score (Weighted)** | 0.9544 |
| **Precision (Macro)** | 0.8074 |
| **Recall (Macro)** | 0.8040 |
| **F1-score (Macro)** | **0.8056** |

<table>
  <tr>
    <td align="center" width="50%"><img src="results/evaluation_metrics.png" alt="Evaluation Metrics" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="results/classification_report.png" alt="Classification Report" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><sub>สรุปคะแนนรวมของแบบจำลอง</sub></td>
    <td align="center"><sub>คะแนนแยกตามคลาส (N, S, V, F, Q)</sub></td>
  </tr>
</table>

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

<table>
  <tr>
    <td align="center"><img src="figures/2_tuning_depth_curve.png" alt="Tuning Depth Curve" style="max-width: 85%;"></td>
  </tr>
  <tr>
    <td align="center"><sub>กราฟเปรียบเทียบ Accuracy และ F1 ตามค่า max_depth</sub></td>
  </tr>
</table>

### 3. แผนภาพวิเคราะห์ผล

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/1_class_distribution.png" alt="Class Distribution" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/3_confusion_matrix.png" alt="Confusion Matrix" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><sub>การกระจายจำนวนตัวอย่างแต่ละคลาส (Train / Test)</sub></td>
    <td align="center"><sub>Confusion Matrix (จำนวนจริงและสัดส่วน)</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figures/4_decision_tree_structure.png" alt="Decision Tree Structure" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/5_feature_importance.png" alt="Feature Importance" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><sub>โครงสร้างต้นไม้ตัดสินใจ 2 ชั้นแรก (Top 2 Levels)</sub></td>
    <td align="center"><sub>ความสำคัญของจุดเวลาเทียบกับคลื่นหัวใจเฉลี่ย</sub></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="figures/6_per_class_metrics.png" alt="Per-Class Metrics" style="max-width: 70%;"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><sub>เปรียบเทียบ Precision, Recall และ F1-score แยกตามคลาส</sub></td>
  </tr>
</table>

---

## Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn">
</p>

## วิธีติดตั้งและรัน (Windows)

1. ติดตั้งไลบรารี:
```powershell
python -m pip install -r requirements.txt
```

2. ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) และนำไฟล์ `mitbih_train.csv` และ `mitbih_test.csv` ไปวางไว้ที่ `ML-03-Classification\heartbeat-dataset\`

3. รันโปรแกรม:
```powershell
# ค่าเริ่มต้น: ชุดข้อมูล MIT-BIH พร้อมจูน max_depth อัตโนมัติ
python train_run.py

# ชุดข้อมูล PTB (2 คลาส: Normal / Abnormal)
python train_run.py --dataset ptb
```

---

## สรุปผลการทดลอง

- **ประสิทธิภาพ:** Decision Tree ที่ `max_depth=None` และ `class_weight="balanced"` ได้ค่า **Accuracy = 95.45%**, **Weighted F1 = 0.9544** และ **Macro F1 = 0.8056** โดยไม่จำเป็นต้องปรับมาตราส่วนข้อมูล (Feature Scaling)
- **ข้อจำกัด:** ค่า Train Accuracy เท่ากับ **1.0000** บ่งชี้ถึงภาวะ Overfitting เมื่อไม่จำกัดความลึกของต้นไม้ และความแม่นยำในคลาสส่วนน้อยยังต่ำกว่าคลาสปกติ
- **แนวทางพัฒนาต่อ:** จำกัดความลึกที่ประมาณ `25–30` หรือเปลี่ยนไปใช้โมเดลแบบ Ensemble เช่น **Random Forest** และ **XGBoost** เพื่อลด Overfitting และเพิ่มความแม่นยำในคลาสส่วนน้อย

## แหล่งอ้างอิง

- [Kaggle: ECG Heartbeat Categorization Dataset — Shayan Fazeli](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- M. Kachuee, S. Fazeli, and M. Sarrafzadeh, *ECG Heartbeat Classification: A Deep Transferable Representation*, IEEE ICHI, 2018.
- [Scikit-learn Documentation: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
