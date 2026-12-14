# ML-02-Clustering: ECG Heartbeat K-Means Clustering

โปรเจกต์จัดกลุ่มคลื่นไฟฟ้าหัวใจ (ECG Heartbeat Categorization Dataset จาก Kaggle: `shayanfazeli/heartbeat`) ด้วยอัลกอริทึม K-Means Clustering

## โครงสร้างโปรเจกต์
```
ML-02-Clustering/
├── .vscode/settings.json
├── heartbeat-dataset/     # วางไฟล์ CSV จาก Kaggle ที่นี่
├── figures/               # กราฟผลลัพธ์ (.png)
├── results/               # ตารางผลลัพธ์ (.csv / .json)
├── load_data.py           # โหลดข้อมูล MIT-BIH หรือ PTB
├── preprocess.py          # ทำความสะอาดข้อมูล, Scaling และ PCA
├── k_mean.py              # K-Means (เขียนเองด้วย NumPy + รองรับ sklearn)
├── evaluation.py          # คำนวณ Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI, NMI, Purity
├── tune_kmean.py          # ทดลองหาค่า K ที่เหมาะสม (Elbow Method & Silhouette)
├── plot_result.py         # วาดกราฟ 2D PCA, รูปคลื่น Centroid และ Heatmap
├── k_cluster_run.py       # ไฟล์หลักสำหรับรันทั้งหมด
└── requirements.txt
```

## การเตรียม Dataset
ดาวน์โหลดไฟล์จาก [Kaggle Heartbeat Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้วนำไปวางไว้ในโฟลเดอร์ `heartbeat-dataset/`:
- สำหรับ MIT-BIH (5 คลาส): `mitbih_train.csv`, `mitbih_test.csv`
- สำหรับ PTB Diagnostic (2 คลาส): `ptbdb_normal.csv`, `ptbdb_abnormal.csv`

## วิธีติดตั้งและรัน
```bash
pip install -r requirements.txt

# รันแบบมาตรฐาน (ใช้ MIT-BIH test set, k=5, K-Means ที่เขียนเองด้วย NumPy)
python k_cluster_run.py --dataset mitbih --k 5 --use-scratch

# รันพร้อม Tune หาค่า K ที่เหมาะสม (k=2 ถึง 10)
python k_cluster_run.py --dataset mitbih --k 5 --tune

# รันกับชุดข้อมูล PTB (2 คลาส)
python k_cluster_run.py --dataset ptb --k 2 --use-scratch
```
