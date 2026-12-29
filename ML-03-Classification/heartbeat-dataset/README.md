# Heartbeat Dataset

ไฟล์ข้อมูล `.csv` มีขนาดใหญ่เกินลิมิตของ GitHub จึงไม่ได้อัปโหลดขึ้นบน Repository นี้

## วิธีเตรียมข้อมูล
1. ดาวน์โหลดชุดข้อมูลจาก [Kaggle: ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
2. แตกไฟล์แล้วนำไฟล์ต่อไปนี้มาวางไว้ในโฟลเดอร์ `heartbeat-dataset/`:
   - สำหรับ **MIT-BIH (5 คลาส)**: `mitbih_train.csv` และ `mitbih_test.csv`
   - สำหรับ **PTB Diagnostic (2 คลาส)**: `ptbdb_normal.csv` และ `ptbdb_abnormal.csv`
