# ML-03-Classification: ECG Heartbeat Classification (Decision Tree)

โปรเจกต์ศึกษาหลักการทำงานของ **การจำแนกข้อมูล (Classification)** ด้วยอัลกอริทึม **Decision Tree Classifier** (Supervised Learning) สำหรับสัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) เพื่อวิเคราะห์และจำแนกรูปแบบการเต้นของหัวใจจากข้อมูลอนุกรมเวลา 187 มิติ พร้อมการปรับแต่งค่าพารามิเตอร์ `max_depth` และการประเมินประสิทธิภาพของแบบจำลอง

### Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| **Dataset** | [Kaggle: ECG Heartbeat Categorization Dataset (`shayanfazeli/heartbeat`)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **Subset Used** | MIT-BIH Arrhythmia (`mitbih_train.csv` / `mitbih_test.csv`) |
| **Train / Test Samples** | 87,554 train / 21,892 test samples |
| **Features** | 187 features (125 Hz ECG waveform) |
| **Classes** | 5 classes (`0: N`, `1: S`, `2: V`, `3: F`, `4: Q`) |
| **Data Cleaning** | ลบแถวที่มีค่า `NaN` หรือ `Infinity` (`clean_data`) |
| **Scaling** | ไม่จำเป็นสำหรับ Decision Tree (รองรับ `--use-scaling` เป็นตัวเลือกเสริม) |
| **Model** | `DecisionTreeClassifier` (`criterion="gini"`, `class_weight="balanced"`, `random_state=42`) |

## Workflow Flowchart

```mermaid
flowchart TD
    A([เริ่มต้น]) --> B[โหลดข้อมูล mitbih_train.csv และ mitbih_test.csv]
    B --> C[ทำความสะอาดข้อมูล: ลบค่า NaN / Inf]
    C --> D[เตรียมข้อมูลสำหรับการเรียนรู้]
    D --> E[วาดกราฟการกระจายคลาส 1_class_distribution.png]
    D --> F[จูนค่า max_depth: 5, 10, 15, 20, 25, 30, None]
    F --> G[เลือก max_depth ที่ให้ Macro F1 สูงสุด: None]
    G --> H[ฝึกโมเดล Decision Tree และทำนายผลบน Test Set]
    H --> I[ประเมินผล: Accuracy, Precision, Recall, F1, Confusion Matrix]
    I --> J[บันทึกกราฟ 6 รูปลง figures/ และตารางผลลัพธ์ CSV/JSON/PNG ลง results/]
    J --> K([สิ้นสุด])
```

## Project Structure

```text
ML-03-Classification/
├── figures/                   # รูปกราฟผลลัพธ์ทั้งหมด (6 รูป)
├── heartbeat-dataset/         # โฟลเดอร์สำหรับวางไฟล์ CSV จาก Kaggle
│   └── README.md              # คำแนะนำแหล่งดาวน์โหลดชุดข้อมูล
├── results/                   # ผลลัพธ์ตัวเลขและรูปตาราง (CSV / JSON / PNG)
├── decision_tree_model.py     # สร้างและจูนค่า max_depth ของ Decision Tree
├── evaluation.py              # คำนวณ Metrics และ Confusion Matrix
├── load_data.py               # โหลดข้อมูล MIT-BIH หรือ PTB
├── plot_result.py             # สร้างกราฟ 6 รูป และแปลงตารางผลลัพธ์เป็น PNG
├── preprocess.py              # ทำความสะอาดข้อมูล
├── README.md                  # เอกสารอธิบายโปรเจกต์และสรุปผลการทดลอง
├── requirements.txt           # รายการไลบรารีที่ต้องติดตั้ง
└── train_run.py               # ไฟล์หลักสำหรับรันการทดลองทั้งหมด
```

### Classification Performance

ผลการประเมินประสิทธิภาพของแบบจำลอง Decision Tree ที่ **`criterion="gini"`**, **`max_depth=None`**, **`class_weight="balanced"`**:

| Metric | Value |
| :--- | ---: |
| **Accuracy** | **0.9545** |
| **Precision (Weighted)** | 0.9543 |
| **Recall (Weighted)** | **0.9545** |
| **F1-score (Weighted)** | 0.9544 |
| **Precision (Macro)** | 0.8074 |
| **Recall (Macro)** | 0.8040 |
| **F1-score (Macro)** | **0.8056** |

**Summary:** โมเดล Decision Tree สามารถจำแนกจังหวะคลื่นหัวใจได้แม่นยำสูงถึง **95.45%** (Weighted F1 = 0.9544) และเมื่อเปิดใช้ `class_weight="balanced"` เพื่อชดเชยปัญหาความไม่สมดุลของคลาสใน MIT-BIH ค่า Macro F1 อยู่ที่ **0.8056**

<table>
  <tr>
    <td align="center" width="50%"><img src="results/evaluation_metrics.png" alt="Evaluation Metrics" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="results/classification_report.png" alt="Classification Report" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>Evaluation Metrics Summary</b><br>ตารางสรุปตัวชี้วัดประสิทธิภาพภาพรวม</td>
    <td align="center"><b>Per-Class Classification Report</b><br>คะแนน Precision, Recall, F1-score แยกทีละคลาส</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figures/1_class_distribution.png" alt="Class Distribution" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/3_confusion_matrix.png" alt="Confusion Matrix" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>Class Distribution (Train vs. Test)</b><br>สัดส่วนจำนวนตัวอย่างของแต่ละคลาสในชุดฝึกและชุดทดสอบ</td>
    <td align="center"><b>Confusion Matrix (Counts & Normalized)</b><br>ตารางเปรียบเทียบคลาสที่ทำนายกับคลาสจริง</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figures/4_decision_tree_structure.png" alt="Decision Tree Structure" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/5_feature_importance.png" alt="Feature Importance" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>Decision Tree Structure (Top 2 Levels)</b><br>โครงสร้างการตัดสินใจ 2 ชั้นแรกของต้นไม้</td>
    <td align="center"><b>ECG Feature Importance</b><br>ความสำคัญของแต่ละจุดเวลาเทียบกับรูปคลื่นหัวใจเฉลี่ย</td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="figures/6_per_class_metrics.png" alt="Per-Class Metrics" style="max-width: 70%;"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><b>Per-Class Precision, Recall, and F1-score</b><br>เปรียบเทียบประสิทธิภาพการจำแนกแยกตามแต่ละคลาส (N, S, V, F, Q)</td>
  </tr>
</table>

<hr>

### Fine-Tuning `max_depth`

ผลการทดลองปรับค่า `max_depth` ตั้งแต่ `5` ถึง `None` (ไม่จำกัดความลึก):

| `max_depth` | Train Accuracy | Test Accuracy | Macro F1 |
| :---: | ---: | ---: | ---: |
| 5 | 0.7885 | 0.7811 | 0.5475 |
| 10 | 0.8940 | 0.8752 | 0.6587 |
| 15 | 0.9538 | 0.9201 | 0.7329 |
| 20 | 0.9790 | 0.9401 | 0.7690 |
| 25 | 0.9866 | 0.9455 | 0.7855 |
| 30 | 0.9906 | 0.9482 | 0.7954 |
| **None** | **1.0000** | **0.9545** | **0.8056** |

**Conclusion:** เมื่อความลึกของต้นไม้เพิ่มขึ้นทั้ง Test Accuracy และ Macro F1 เพิ่มขึ้นอย่างต่อเนื่อง โดย **`max_depth=None`** ให้ค่า Macro F1 สูงสุดที่ `0.8056` และ Test Accuracy `0.9545` อย่างไรก็ตามค่า Train Accuracy ที่แตะ `1.0000` บ่งชี้ว่าโมเดลเริ่มมีแนวโน้มจำข้อมูลฝึกแน่นเกินไป (Overfitting) ซึ่งในงานจริงอาจเลือกจำกัดความลึกที่ประมาณ `25–30` หรือเปลี่ยนไปใช้ Random Forest / Gradient Boosting เพื่อลด Overfitting

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/2_tuning_depth_curve.png" alt="Tuning Depth Curve" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="results/tuning_results.png" alt="Tuning Results Table" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>Train vs. Test Accuracy & F1-score by max_depth</b><br>แนวโน้มประสิทธิภาพเมื่อปรับความลึกของต้นไม้ตัดสินใจ</td>
    <td align="center"><b>Tuning Results Table</b><br>ตารางเปรียบเทียบผลลัพธ์การจูนค่า max_depth ทั้ง 7 รอบ</td>
  </tr>
</table>

<hr>

## Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn">
</p>

## Installation on Windows

1. ติดตั้งไลบรารีที่จำเป็น:
```powershell
python -m pip install -r requirements.txt
```

2. ดาวน์โหลดชุดข้อมูลจาก [Kaggle: ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้วนำ `mitbih_train.csv` และ `mitbih_test.csv` ไปวางไว้ในโฟลเดอร์ `ML-03-Classification\heartbeat-dataset\`

3. รันโปรแกรม:
```powershell
# รันด้วยค่าเริ่มต้น (MIT-BIH, จูน max_depth อัตโนมัติ, สร้างกราฟ 6 รูป และรูปตารางผลลัพธ์ 3 รูป)
python train_run.py

# รันด้วยชุดข้อมูล PTB (2 คลาส: Normal / Abnormal)
python train_run.py --dataset ptb
```

## Summary

จากการทดลองจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (MIT-BIH) ด้วยอัลกอริทึม **Decision Tree** พบว่าสามารถจำแนกได้อย่างมีประสิทธิภาพสูง (**Accuracy 95.45%**, **Weighted F1 = 0.9544**, **Macro F1 = 0.8056** ที่ `max_depth=None`) โดยไม่ต้องทำ Feature Scaling และสามารถตีความเหตุผลการตัดสินใจผ่านโครงสร้างต้นไม้และค่า Feature Importance ได้ง่าย ข้อจำกัดหลักคือมีความเสี่ยงเกิด Overfitting เมื่อปล่อยให้ต้นไม้ลึกไม่จำกัด (Train Accuracy = 100%) และความแม่นยำในคลาสส่วนน้อยยังต่ำกว่าคลาสปกติ จึงสามารถต่อยอดด้วย **Random Forest**, **XGBoost/LightGBM** หรือ **1D-CNN** เพื่อเพิ่มความเสถียรและความแม่นยำในคลาสที่พบได้น้อย

## References

[1] Shayan Fazeli, *ECG Heartbeat Categorization Dataset*, Kaggle, https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] M. Kachuee, S. Fazeli, and M. Sarrafzadeh, *ECG Heartbeat Classification: A Deep Transferable Representation*, IEEE International Conference on Healthcare Informatics (ICHI), 2018.

[3] Scikit-learn Developers, *Decision Trees*, https://scikit-learn.org/stable/modules/tree.html
