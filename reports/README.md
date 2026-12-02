# Chỉ mục báo cáo

Thư mục này chỉ giữ các kết quả đã được chọn để tham khảo lâu dài. Các lần chạy thử và cache phải ghi vào `work/reports/`; chỉ chuyển kết quả vào đây sau khi đã kiểm tra.

## Báo cáo hiện hành

- [So sánh 90d và 1095d năm 2026](./current/comparison_90d_vs_1095d_2026/report.md)
- [Poisson và Binary 1095d, giai đoạn 2025–2026](./current/poisson_binary_1095d_2025_2026/report.md)
- [So sánh mô hình 90d mới nhất](./current/model_comparison_90d_2026/report.md)

## Nghiên cứu được giữ lại

- **Mốc xếp hạng Top-3:** tần suất 90 ngày, giữ cách phá hòa ưu tiên số nhỏ, đạt **1.503 lượt trúng, +7.452.000 VND, ROI +5,27%** trên cùng 1.745 ngày từ 2022 đến 05/11/2026. Poisson Prize 90d đạt 1.438 lượt và ROI +0,72%; không dùng nó làm ứng viên vượt mốc này.
- [So sánh chọn lọc với Poisson Prize và các xếp hạng tần suất](./research/selective_xsmb_top3_2022_2026/report.md)
- [Điểm lag-1, chuyển tiếp chữ số theo giải và kiểm định đảo ngày theo cửa sổ](./research/xsmb_nonmonotone_scores_2022_2026/report.md)
- [Kiểm định tự tương quan số lần xuất hiện theo độ trễ](./research/xsmb_serial_dependence_2022_2026/report.md): tổng sáu độ trễ giai đoạn 2022–2026 có xác suất đuôi 0,587 dưới 500 lần đảo nguyên kỳ quay trong từng năm; dừng nghiên cứu thêm mô hình đếm gộp.
- [Chọn K theo lợi nhuận từ các năm trước](./research/frequency90_topk_walkforward_2022_2026/report.md) · [Kiểm tra đóng góp từng hạng](./research/frequency90_marginal_rank_walkforward_2022_2026/report.md)
- [Bỏ phiếu trực tuyến](./research/online_xsmb_top3_ensemble_2022_2026/report.md) · [Ranker trực tiếp](./research/xsmb_direct_top3_ranker_2022_2026/report.md) · [Mục tiêu và lịch huấn luyện](./research/xsmb_objective_refit_2022_2026/report.md) · [Loại mã số khỏi ranker](./research/xsmb_ranker_identity_ablation_2022_2026/report.md)
- [Co rút theo hàng chục/hàng đơn vị](./research/xsmb_tens_units_shrinkage_2022_2026/report.md) · [Phá hòa tần suất](./research/frequency90_shrunk_tiebreak_2022_2026/report.md) · [Thích ứng điểm đổi chế độ](./research/frequency90_change_point_2022_2026/report.md)
- Các báo cáo xếp hạng trên dùng snapshot **06/11/2026** và dừng tại **05/11/2026**. Hai kiểm toán dưới đây dùng snapshot **29/11/2026**; chúng không cùng kỳ dữ liệu.
- [Kiểm toán tín hiệu dự báo XSMB 2005–2026](./research/stable_signal_2005_2026/report.md)
- [Đối chiếu nguồn độc lập XSMB và lệch chữ số năm 2024](./research/xsmb_independent_archive_audit/report.md)

- [Giới hạn Top-3 trong 000–099](./research/top3_000_099_2025_2026/report.md)
- [Top-3 ba chữ số 000–999](./research/top3_3digit_2025_2026/report.md)
- [Nghiên cứu mô hình nền](./research/baseline_model_2026/report.md)
- [Phụ thuộc cặp số](./research/pair_dependence_2026/report.md)
- [Chiến lược tránh số lặp](./research/repeat_strategy_90d/report.md)
- [Tín hiệu tần suất 90 ngày trên lịch sử dài](./research/short_horizon_persistence_2005_2026/report.md)
- [So sánh tần suất 90 ngày với Poisson chính](./research/short_horizon_persistence_2005_2026/poisson_comparison.md)
- [Báo cáo lãi/lỗ từng tháng năm 2026](./research/short_horizon_persistence_2005_2026/monthly_comparison_2026.md)
- [Poisson cửa sổ 90 ngày so với Poisson toàn lịch sử, 2024–2026](./research/poisson_window_90d_vs_expanding_2024_2026/report.md)
- [Poisson toàn lịch sử cố định, holdout năm 2026](./research/default_poisson_2026/report.md)
- [So sánh các biến thể Poisson năm 2026](./research/poisson_variants_2026_to_2026-11-05/report.md)
- [Báo cáo Poisson daily cũ (đã thay thế)](./research/poisson_daily_refit_comparison_2026/report.md)
- [Đối chiếu Poisson 90d và mặc định, 01–05/11/2026](./research/poisson_daily_refit_comparison_2026_nov01_05/report.md)
- [So sánh đủ 4 model với cửa sổ train 90 ngày, 2026 đến 05/11](./research/all_models_2026_90d_daily_refit_to_2026-11-05/report.md)

## Kiểm toán

- [Kiểm toán Binary 1095d Q3/2026](./audits/binary_1095d_q3_2026/report.md)
- [Kiểm toán mô hình 2026](./audits/model_2026/audit.md)
- [Chẩn đoán tín hiệu](./audits/signal_2026/report.md)
- Dữ liệu kiểm toán nguồn: [`raw_prize_2026/audit.json`](./audits/raw_prize_2026/audit.json)

## Dữ liệu vận hành

- [`paper_trial/`](./paper_trial/) là sổ paper-trading đang hoạt động, không phải báo cáo lịch sử để dọn tự động.
- [`prize_model_2026-10-30/`](./prize_model_2026-10-30/) chứa snapshot nguồn, mô hình và kết quả huấn luyện cần cho khả năng tái lập.

Các báo cáo cũ và cache đã được chuyển ra kho lưu trữ cạnh dự án, không bị xóa vĩnh viễn.
