# Fashion MNIST Classifier - Flask Demo App

Ứng dụng Flask để demo model Fashion MNIST CNN đã được train và đăng ký trên MLflow (Databricks UC).

## Tính năng

-  Upload ảnh quần áo/phụ kiện (click hoặc drag & drop)
-  Dự đoán class sử dụng model từ Databricks UC
-  Hiển thị top 3 dự đoán với độ tin cậy và visualization
-  Reload model từ Databricks UC mà không cần restart app
-  Hiển thị thông tin model chi tiết (version, metrics, hyperparameters)
-  Giao diện đẹp, responsive, dễ sử dụng
-  Docker support với CI/CD pipeline
-  Bảo mật với environment variables

## Yêu cầu

- Python 3.8+
- Databricks token và host để truy cập model registry
- Model đã được đăng ký trên Databricks UC với tên: `workspace.default.fashion_mnist_cnn`
- Model có alias `production`

## Cài đặt

1. **Clone repository và di chuyển vào thư mục:**

```bash
cd MLOps
```

2. **Cài đặt dependencies:**

```bash
pip install -r requirements.txt
```

3. **Cấu hình biến môi trường:**

Tạo file `.env` từ template `.env.example`:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux/Mac
cp .env.example .env
```

Sau đó chỉnh sửa file `.env` và điền thông tin Databricks của bạn:

```env
DATABRICKS_TOKEN=your_databricks_token_here
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
MODEL_NAME=workspace.default.fashion_mnist_cnn
MODEL_ALIAS=production
```

**Lưu ý:** File `.env` đã được thêm vào `.gitignore` để bảo mật thông tin. Không commit file `.env` lên Git!

## Chạy ứng dụng

```bash
python app.py
```

Ứng dụng sẽ chạy tại: `http://localhost:5000`

## Sử dụng

1. Mở trình duyệt và truy cập `http://localhost:5000`
2. Upload một ảnh quần áo/phụ kiện bằng cách:
   - Click nút "Chọn Ảnh" hoặc
   - Kéo thả ảnh vào vùng upload
3. Click nút "Dự Đoán"
4. Xem kết quả dự đoán và độ tin cậy

## Model Input/Output

- **Input:** Ảnh grayscale 28x28 pixels, giá trị pixel normalized về [0, 1]
- **Output:** 10 classes Fashion MNIST:
  - T-shirt/top
  - Trouser
  - Pullover
  - Dress
  - Coat
  - Sandal
  - Shirt
  - Sneaker
  - Bag
  - Ankle boot

## API Endpoints

### GET `/`
Trang chủ với form upload ảnh

### POST `/predict`
Xử lý prediction từ ảnh upload

**Request:**
- Content-Type: `multipart/form-data`
- Body: `image` (file)

**Response:**
```json
{
  "predicted_class": "T-shirt/top",
  "confidence": 0.95,
  "all_predictions": {
    "T-shirt/top": 0.95,
    "Trouser": 0.02,
    ...
  },
  "top3": [
    {"class": "T-shirt/top", "confidence": 0.95},
    {"class": "Shirt", "confidence": 0.03},
    {"class": "Pullover", "confidence": 0.01}
  ],
  "image_base64": "..."
}
```

### GET `/health`
Health check endpoint để kiểm tra model đã load thành công chưa

### GET `/model-info`
Lấy thông tin chi tiết về model đang được sử dụng

### POST `/reload-model`
Reload model từ Databricks UC (không cần restart app)

## Xử lý Ảnh

Ứng dụng tự động:
- Resize ảnh về 28x28 pixels
- Convert sang grayscale
- Normalize pixel values về [0, 1]
- Thêm batch và channel dimensions cho CNN input

## Lưu ý

- Model được cache trong memory sau lần load đầu tiên
- Ảnh upload sẽ được resize về 28x28, có thể làm mất một số chi tiết
- Model hoạt động tốt nhất với ảnh quần áo/phụ kiện rõ ràng, nền đơn giản

## Troubleshooting

### Lỗi kết nối Databricks
- Kiểm tra `DATABRICKS_TOKEN` và `DATABRICKS_HOST` đã đúng chưa
- Đảm bảo token còn hiệu lực
- Kiểm tra network connection

### Model không load được
- Kiểm tra model đã được đăng ký trên Databricks UC chưa
- Kiểm tra model có alias `production` chưa
- Xem log trong console để biết chi tiết lỗi

### Ảnh không được xử lý
- Đảm bảo file là định dạng ảnh hợp lệ (jpg, png, etc.)
- Kiểm tra kích thước file không quá 16MB

## License

MIT

