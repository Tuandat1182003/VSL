# VSL Demo (local): Speech → Text → Sign tokens

Mục tiêu: demo web nhỏ chạy local cho phạm vi **câu giao tiếp hàng ngày**:

- Thu âm trên web → gửi lên backend
- Backend dùng **Whisper local** (faster-whisper) để Speech→Text
- Backend chuyển Text→danh sách **token ký hiệu (gloss)** (rule-based MVP)
- Frontend phát asset ký hiệu nếu có trong `frontend/assets/signs/`

## Yêu cầu môi trường

- **Node.js** (khuyến nghị 18+)
- **Python** (3.10+)
- **ffmpeg** (để decode audio webm/ogg từ trình duyệt sang wav)

## Cài đặt

### 1) Backend (Node)

Mở terminal tại `backend/`:

```bash
npm install
npm run start
```

Backend chạy tại `http://localhost:3001` và sẽ phục vụ luôn frontend demo.

### 2) ML (Python)

Mở terminal tại root project:

```bash
python -m pip install -r ml/requirements.txt
```

Lần đầu chạy model sẽ được download tự động (tùy theo model).

## Chạy demo

1. Chạy backend: `npm run start` trong `backend/`
2. Mở `http://localhost:3001`
3. Bấm **Bắt đầu thu** → **Dừng** → **Gửi**

Nếu bạn gặp lỗi `ffmpeg not found`, hãy cài ffmpeg và đảm bảo lệnh `ffmpeg` chạy được trong terminal.

## Biến môi trường (tuỳ chọn)

Bạn có thể set trong PowerShell trước khi chạy backend:

```powershell
$env:PORT="3001"
$env:PYTHON_BIN="python"
$env:FFMPEG_BIN="ffmpeg"
$env:WHISPER_MODEL="small"
```

Nếu bạn muốn lưu cấu hình mẫu: xem `backend/env.example`.

## Tối ưu cho GPU RTX 3050 (Laptop)

Mình đã tạo sẵn preset trong `backend/.env` để chạy Whisper bằng CUDA.

- `WHISPER_DEVICE=cuda`
- `WHISPER_COMPUTE_TYPE=int8_float16` (hợp lý cho VRAM laptop)
- `WHISPER_MODEL=medium`

Kiểm tra GPU nhận đúng:

```bash
nvidia-smi
```

Sau đó chỉ cần chạy:

```bash
cd backend
npm start
```

## Thêm assets ký hiệu

Frontend sẽ tìm asset theo token ở `frontend/assets/signs/` với các định dạng:

- `.mp4`, `.webm`, `.gif`, `.png`, `.jpg`, `.jpeg`

Ví dụ nếu token là `xin_chao`, bạn thêm:

- `frontend/assets/signs/xin_chao.mp4`

## Tuỳ biến luật Text → gloss

Chỉnh trong:

- `backend/src/textToGloss.js` (PHRASE_RULES, STOPWORDS)
- `backend/signDictionary.json` (map token → tên file base)

## Huấn luyện STT riêng (transfer learning)

Nếu bạn muốn tự fine-tune mô hình voice->text cho bộ từ vựng của bạn, xem:

- `training/README_TRAIN.md`
- `training/train_whisper_vi.py`
- `training/infer_whisper_vi.py`


