# ML-03-Classification: ECG Heartbeat Classification (Decision Tree)

โปรเจกต์ศึกษาการจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) ด้วยอัลกอริทึม **Decision Tree Classifier** (Supervised Learning) เพื่อวิเคราะห์และจำแนกรูปแบบการเต้นของหัวใจจากข้อมูลอนุกรมเวลา 187 มิติ

### Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| **Dataset** | [Kaggle: ECG Heartbeat Categorization Dataset (`shayanfazeli/heartbeat`)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **Default Subset** | MIT-BIH Arrhythmia (`mitbih_train.csv` / `mitbih_test.csv`) |
| **Features** | 187 features (125 Hz ECG waveform) |
| **Classes** | 5 classes (`0: N`, `1: S`, `2: V`, `3: F`, `4: Q`) |
| **Data Cleaning** | ลบแถวที่มีค่า `NaN` หรือ `Infinity` (`clean_data`) |
| **Scaling** | ไม่จำเป็นสำหรับ Decision Tree (เปิดใช้ได้ด้วย `--use-scaling`) |
| **Model** | `DecisionTreeClassifier` (`criterion="gini"`, `class_weight="balanced"`, `random_state=42`) |

## Workflow Flowchart

```mermaid
flowchart TD
    A([เริ่มต้น]) --> B[โหลดข้อมูล mitbih_train.csv และ mitbih_test.csv]
    B --> C[ทำความสะอาดข้อมูล: ลบค่า NaN / Inf]
    C --> D[เตรียมข้อมูลสำหรับการเรียนรู้]
    D --> E[วาดกราฟการกระจายคลาส 1_class_distribution.png]
    D --> F[จูนค่า max_depth: 5, 10, 15, 20, 25, 30, None]
    F --> G[เลือก max_depth ที่ให้ Macro F1 สูงสุด]
    G --> H[ฝึกโมเดล Decision Tree และทำนายผลบน Test Set]
    H --> I[ประเมินผล: Accuracy, Precision, Recall, F1, Confusion Matrix]
    I --> J[บันทึกผลลัพธ์ลง results/ และกราฟ 6 รูปลง figures/]
    J --> K([สิ้นสุด])
```

## Project Structure

```text
ML-03-Classification/
├── figures/                   # รูปกราฟผลลัพธ์ (6 รูป)
├── heartbeat-dataset/         # วางไฟล์ CSV จาก Kaggle ที่นี่
│   └── README.md              # คำแนะนำแหล่งดาวน์โหลดชุดข้อมูล
├── results/                   # ผลลัพธ์ตัวเลขและตาราง (.json / .csv)
├── decision_tree_model.py     # สร้างและจูนค่า max_depth ของ Decision Tree
├── evaluation.py              # คำนวณ Metrics และ Confusion Matrix
├── load_data.py               # โหลดข้อมูล MIT-BIH หรือ PTB
├── plot_result.py             # สร้างกราฟผลลัพธ์ทั้ง 6 รูป
├── preprocess.py              # ทำความสะอาดข้อมูล
├── requirements.txt           # รายการไลบรารีที่ต้องติดตั้ง
├── train_run.py               # ไฟล์หลักสำหรับรันการทดลองทั้งหมด
└── README.md                  # เอกสารอธิบายโปรเจกต์
```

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
# รันด้วยค่าเริ่มต้น (MIT-BIH, จูน max_depth อัตโนมัติ, สร้างกราฟ 6 รูป)
python train_run.py

# รันด้วยชุดข้อมูล PTB (2 คลาส: Normal / Abnormal)
python train_run.py --dataset ptb
```

## References

[1] Shayan Fazeli, *ECG Heartbeat Categorization Dataset*, Kaggle, https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] M. Kachuee, S. Fazeli, and M. Sarrafzadeh, *ECG Heartbeat Classification: A Deep Transferable Representation*, IEEE ICHI, 2018.

[3] Scikit-learn Developers, *Decision Trees*, https://scikit-learn.org/stable/modules/tree.html
