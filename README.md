# Phân tích log: LLM so với Drain

Đồ án môn NT539 (AI ứng dụng trong mạng và truyền thông), lớp NT539.R11, nhóm 09:
Đặng Nam Anh (23520037), Đỗ Minh Nhật (23521095).

Câu hỏi: LLM chuẩn hóa log có chính xác hơn Drain không, có giúp phát hiện bất thường
tốt hơn không, và tốn thêm bao nhiêu chi phí?

Quy trình: log thô → chuẩn hóa thành template (Drain hoặc LLM có bộ nhớ đệm) → đếm template
theo block (HDFS) hoặc đoạn 100 dòng (BGL) → Logistic Regression.

## 1. Yêu cầu

- Python 3.10 trở lên
- [Ollama](https://ollama.com/download), đang chạy
- Khoảng 3 GB đĩa trống cho dữ liệu; nên có GPU
- Không cần API key (gpt-oss-20b qua Groq chỉ là mốc tham chiếu, không bắt buộc)

## 2. Cài đặt (Windows PowerShell)

```powershell
git clone https://github.com/NahDang245/NT539.R11_Group9.git nt539
cd nt539
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull qwen2.5:7b
ollama pull gemma3:4b
```

Nếu PowerShell báo không được chạy script:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

Linux/macOS: thay dòng kích hoạt bằng `source .venv/bin/activate`, dùng `curl` thay `curl.exe`.

## 3. Dữ liệu (Loghub)

Bộ mẫu 2.000 dòng (đủ để chạy thử):

```powershell
mkdir data/raw -Force
curl.exe -L -o data/raw/HDFS_2k.log_structured.csv https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log_structured.csv
curl.exe -L -o data/raw/BGL_2k.log_structured.csv https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log_structured.csv
```

Dữ liệu đầy đủ (chỉ cần khi chạy toàn bộ):

```powershell
curl.exe -L -C - -o data/raw/HDFS_v1.zip "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
curl.exe -L -C - -o data/raw/BGL.zip "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
Expand-Archive data/raw/HDFS_v1.zip -DestinationPath data/raw/HDFS_v1
Expand-Archive data/raw/BGL.zip -DestinationPath data/raw/BGL
```

Sau bước này trong `data/raw` phải có `HDFS.log`, `anomaly_label.csv`, `BGL.log` (có thể nằm trong thư mục con).

## 4. Chạy

Chạy thử (vài phút, chỉ cần bộ 2.000 dòng):

```powershell
python run_all.py --quick --models llama3.2:3b
```

Kết quả nằm ở `results/final_prompt.csv`.

Chạy đầy đủ (nhiều giờ):

```powershell
python run_all.py
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--models qwen2.5:7b` | chỉ chạy một số model |
| `--skip-nocache` | bỏ đối chứng LLM không cache (phần lâu nhất) |
| `--force` | chạy lại cả những lượt đã có kết quả |

Nếu bị ngắt, chạy lại đúng lệnh đó: các lượt đã xong được bỏ qua.
Bảng chi phí trong `final_cost.csv` cần kết quả của `llama3.2:3b`.

Biểu đồ cho slide (chạy sau khi đã có kết quả):

```powershell
python src/make_charts.py
```

Ảnh được lưu ở `results/charts_slide/`.

## 5. Kết quả chính

Các file trong `results/` được tạo ra sau khi chạy `run_all.py` (thư mục này không đưa lên
repo vì dung lượng lớn). Các bảng dưới đây là kết quả nhóm đã chạy.

| File trong `results/` | Nội dung |
|---|---|
| `final_norm.csv` | PA, GA trên bộ 2.000 dòng |
| `final_prompt.csv` | So sánh 3 prompt × các LLM |
| `final_detect.csv` | Precision, Recall, F1, AUC |
| `final_cost.csv` | Số lần gọi, token, thời gian |
| `charts*/` | Biểu đồ |
| `demo.html` | Trang xem kết quả, tạo bằng `python src/make_demo.py` |

PA / GA trên bộ 2.000 dòng (prompt mặc định `few`, một lượt):

| Phương pháp | HDFS | BGL |
|---|---|---|
| Drain | 0,999 / 1,000 | 0,806 / 0,967 |
| Drain + đổi số | 0,999 / 1,000 | 0,907 / 0,974 |
| Llama 3.2 3B | 0,888 / 1,000 | 0,804 / 0,805 |
| Qwen 2.5 7B | 1,000 / 1,000 | 0,921 / 0,971 |
| Gemma 3 4B | 1,000 / 1,000 | 0,781 / 0,866 |

So sánh prompt trên BGL (PA / GA, một lượt mỗi ô):

| Model | zero | few | rules |
|---|---|---|---|
| Llama 3.2 3B | 0,913 / 0,950 | 0,804 / 0,805 | 0,714 / 0,839 |
| Qwen 2.5 7B | 0,869 / 0,882 | 0,921 / 0,971 | 0,801 / 0,851 |
| Gemma 3 4B | 0,842 / 0,865 | 0,781 / 0,866 | 0,788 / 0,806 |

F1 phát hiện bất thường của LLM gần bằng Drain: HDFS 0,960; BGL chia ngẫu nhiên khoảng 0,996–0,998;
BGL chia theo thời gian 0,511.

## 6. Lưu ý khi đọc số liệu

- **Cách tính PA/GA** (`src/metrics.py`): token nào chứa `<*>` được coi là `<*>`, các `<*>` liền nhau
  được gộp. Cách này dễ hơn so khớp chính xác từng ký tự.
- Ở cả 3 prompt, câu nhắc hỏi lại đều yêu cầu thay số bằng `<*>`; template bị từ chối 2 lần sẽ được
  thay bằng quy tắc đổi số thành `<*>`.
- Kết quả LLM và thời gian chạy phụ thuộc phiên bản Ollama và phần cứng.

## 7. Cấu trúc

```
run_all.py          chạy toàn bộ quy trình
src/prepare.py      lấy mẫu dữ liệu, chia train/test
src/drain_parser.py baseline Drain
src/llm_parser.py   chuẩn hóa bằng LLM + bộ nhớ đệm
src/detect.py       Logistic Regression
src/*_table*.py, summarize.py, make_charts.py   bảng và biểu đồ
src/ (còn lại)      script phân tích lỗi
```

Biểu đồ phân loại lỗi BGL (`s15_phan_loai_loi.png`) dùng số phân loại tay của nhóm (30 cặp),
ghi sẵn trong `TAXONOMY` của `src/make_charts.py`. Các biểu đồ cho slide được tạo bằng
`python src/make_charts.py`, lưu ở `results/charts_slide/`.