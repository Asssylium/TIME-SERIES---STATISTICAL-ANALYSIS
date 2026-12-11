# Sổ dự báo giả lập XSMB

Thời gian: **2026-10-30 đến 2027-01-27** (90 ngày lịch).
Phương án chính: **Poisson Top 5**. Binary và Regularized chỉ là đối chứng. Không dùng tiền thật.

Đã ghi 2 ngày; chờ kết quả 1; bỏ lỡ dự báo 41 ngày.

| Mô hình | Ngày đã chấm | Vốn giả lập | Thu về | Lãi/lỗ | Sụt giảm tối đa |
|---|---:|---:|---:|---:|---:|
| prize_poisson | 1 | 115,000 | 80,000 | -35,000 | 35,000 |
| prize_binary | 1 | 115,000 | 0 | -115,000 | 115,000 |
| regularized | 1 | 115,000 | 160,000 | +45,000 | 0 |

Mỗi mô hình là một tài khoản giả lập riêng. Không cộng vốn/lợi nhuận ba mô hình thành một chiến lược.
Ngày chưa có kết quả và ngày bỏ lỡ dự báo không được tính thành thua. Báo cáo tỷ lệ bao phủ riêng.
Sổ dùng đồng hồ máy và chuỗi băm nội bộ; không phải chứng nhận thời gian độc lập. Báo cáo CSV/JSON có thể tái tạo, không phải sổ gốc.

[Kết quả từng ngày](./daily.csv) · [Bao phủ 90 ngày](./coverage.csv) · [Chi tiết](./summary.json)

## Dự báo đã khóa gần nhất: 2026-12-11

- prize_poisson: **61 · 81 · 62 · 63 · 91**
- prize_binary: **61 · 69 · 63 · 62 · 32**
- regularized: **91 · 14 · 13 · 69 · 61**
