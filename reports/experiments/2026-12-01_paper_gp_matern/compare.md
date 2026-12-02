# RBF 對 Matérn ν=1.5：論文格式一步 GP

## 單步（0.1 s）留出測試

### Δs (m)

| 測試集／分組 | n | kernel | MAE | RMSE | ±2σ 涵蓋 | 平均 4σ 寬 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| close_test／all | 2304 | RBF | 0.02395 | 0.04713 | 63.6% | 0.03903 |
| close_test／all | 2304 | Matérn | 0.00980 | 0.01801 | 97.4% | 0.04043 |
| close_test／paper_gap[0,2] | 803 | RBF | 0.00214 | 0.00567 | 93.4% | 0.01246 |
| close_test／paper_gap[0,2] | 803 | Matérn | 0.00103 | 0.00247 | 97.4% | 0.00881 |
| old_heldout／all | 1168 | RBF | 0.00374 | 0.01053 | 87.8% | 0.01450 |
| old_heldout／all | 1168 | Matérn | 0.00159 | 0.00354 | 93.1% | 0.00985 |
| speed06_test／all | 2368 | RBF | 0.00347 | 0.00881 | 88.0% | 0.01498 |
| speed06_test／all | 2368 | Matérn | 0.00175 | 0.00414 | 91.3% | 0.00981 |

### Δd (m)

| 測試集／分組 | n | kernel | MAE | RMSE | ±2σ 涵蓋 | 平均 4σ 寬 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| close_test／all | 2304 | RBF | 0.00643 | 0.01172 | 95.8% | 0.08839 |
| close_test／all | 2304 | Matérn | 0.00526 | 0.00902 | 96.6% | 0.04510 |
| close_test／paper_gap[0,2] | 803 | RBF | 0.00502 | 0.01320 | 92.0% | 0.02256 |
| close_test／paper_gap[0,2] | 803 | Matérn | 0.00346 | 0.00927 | 92.3% | 0.01564 |
| old_heldout／all | 1168 | RBF | 0.00314 | 0.00594 | 94.4% | 0.02046 |
| old_heldout／all | 1168 | Matérn | 0.00225 | 0.00421 | 96.2% | 0.01644 |
| speed06_test／all | 2368 | RBF | 0.00363 | 0.00686 | 89.0% | 0.01738 |
| speed06_test／all | 2368 | Matérn | 0.00259 | 0.00478 | 93.8% | 0.01509 |

### Δe_ψ (rad)

| 測試集／分組 | n | kernel | MAE | RMSE | ±2σ 涵蓋 | 平均 4σ 寬 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| close_test／all | 2304 | RBF | 0.01679 | 0.02756 | 94.4% | 0.15974 |
| close_test／all | 2304 | Matérn | 0.01604 | 0.02541 | 96.3% | 0.11151 |
| close_test／paper_gap[0,2] | 803 | RBF | 0.01309 | 0.02685 | 92.5% | 0.06858 |
| close_test／paper_gap[0,2] | 803 | Matérn | 0.01435 | 0.02920 | 93.2% | 0.07580 |
| old_heldout／all | 1168 | RBF | 0.00993 | 0.01673 | 94.4% | 0.06368 |
| old_heldout／all | 1168 | Matérn | 0.01120 | 0.01794 | 93.2% | 0.08482 |
| speed06_test／all | 2368 | RBF | 0.01138 | 0.01871 | 90.7% | 0.05731 |
| speed06_test／all | 2368 | Matérn | 0.01294 | 0.02073 | 91.6% | 0.08056 |

### Δv (m/s)

| 測試集／分組 | n | kernel | MAE | RMSE | ±2σ 涵蓋 | 平均 4σ 寬 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| close_test／all | 2304 | RBF | 0.00478 | 0.01096 | 99.0% | 0.11998 |
| close_test／all | 2304 | Matérn | 0.00154 | 0.00214 | 100.0% | 0.05446 |
| close_test／paper_gap[0,2] | 803 | RBF | 0.00700 | 0.01520 | 98.3% | 0.08043 |
| close_test／paper_gap[0,2] | 803 | Matérn | 0.00020 | 0.00036 | 100.0% | 0.01261 |
| old_heldout／all | 1168 | RBF | 0.01813 | 0.03170 | 78.0% | 0.06666 |
| old_heldout／all | 1168 | Matérn | 0.00492 | 0.01520 | 89.2% | 0.01301 |
| speed06_test／all | 2368 | RBF | 0.01935 | 0.02806 | 90.2% | 0.08996 |
| speed06_test／all | 2368 | Matérn | 0.00280 | 0.00753 | 90.9% | 0.01302 |

## 擬合與預測時間

| kernel | 輸出 | 擬合秒數 | 擬合結果 |
| --- | --- | ---: | --- |
| RBF | Δs (m) | 330 | `0.806**2 * RBF(length_scale=[15.8, 0.57, 1.62, 1.58, 20, 17.8, 3.59, 0.639, 2.61, 2.88, 20, 20, 20, 7.82]) + WhiteKernel(noise_level=1e-06)` |
| RBF | Δd (m) | 346 | `0.935**2 * RBF(length_scale=[2.66, 0.61, 0.994, 2.49, 0.406, 4.8, 4.68, 1.4, 2.79, 9.96, 13.6, 1.88, 4.81, 1.7]) + WhiteKernel(noise_level=0.000138)` |
| RBF | Δe_ψ (rad) | 472 | `1.55**2 * RBF(length_scale=[4.68, 0.408, 0.878, 2.63, 0.314, 2.51, 20, 1.91, 1.39, 6.44, 11.4, 8.61, 1.64, 2.04]) + WhiteKernel(noise_level=0.0303)` |
| RBF | Δv (m/s) | 212 | `1.38**2 * RBF(length_scale=[1.29, 20, 20, 0.05, 20, 20, 0.447, 20, 20, 20, 20, 20, 20, 20]) + WhiteKernel(noise_level=1e-06)` |
| Matérn | Δs (m) | 381 | `0.345**2 * Matern(length_scale=[20, 4.4, 4.67, 3.88, 20, 20, 13, 1.54, 4.19, 20, 20, 20, 20, 7.74], nu=1.5) + WhiteKernel(noise_level=1e-06)` |
| Matérn | Δd (m) | 722 | `0.979**2 * Matern(length_scale=[20, 2.05, 2.97, 6.39, 1.09, 20, 20, 2.56, 8.5, 7.66, 20, 3.73, 20, 4.55], nu=1.5) + WhiteKernel(noise_level=1e-06)` |
| Matérn | Δe_ψ (rad) | 1161 | `1.4**2 * Matern(length_scale=[20, 0.928, 1.09, 2.66, 0.578, 5.36, 20, 0.197, 2.53, 2.02, 19.2, 3.09, 20, 0.693], nu=1.5) + WhiteKernel(noise_level=1e-06)` |
| Matérn | Δv (m/s) | 674 | `0.853**2 * Matern(length_scale=[2.78, 20, 20, 0.658, 20, 14, 1.06, 20, 11.5, 20, 20, 20, 20, 20], nu=1.5) + WhiteKernel(noise_level=1e-06)` |

| kernel | 4 個 GP 預測 1 列（ms） | 預測 25 列（ms） |
| --- | ---: | ---: |
| RBF | 18.7 | 80.2 |
| Matérn | 23.3 | 88.5 |

## 多步（1.0 s）離線推演，自車未來取實際紀錄

| 項目 | RBF | Matérn |
| --- | ---: | ---: |
| close.used | 719 | 719 |
| close.0.5s.sampled.s_mae_m | 0.01083 | 0.007627 |
| close.0.5s.sampled.s_bias_m | -0.003324 | -0.0007822 |
| close.0.5s.sampled.d_mae_m | 0.01968 | 0.02085 |
| close.0.5s.sampled.d_p90_abs_m | 0.05062 | 0.06397 |
| close.0.5s.sampled.s_coverage_2std | 0.9694 | 0.9791 |
| close.0.5s.sampled.d_coverage_2std | 0.936 | 0.9569 |
| close.0.5s.sampled.std_s_median_m | 0.01258 | 0.005162 |
| close.0.5s.sampled.std_d_median_m | 0.009168 | 0.01522 |
| close.0.5s.sampled.d_within_sample_range | 0.9277 | 0.9499 |
| close.0.5s.mean.s_mae_m | 0.01066 | 0.006945 |
| close.0.5s.mean.s_bias_m | -0.0028 | 0.0003846 |
| close.0.5s.mean.d_mae_m | 0.01905 | 0.01892 |
| close.0.5s.mean.d_p90_abs_m | 0.04758 | 0.05051 |
| close.1s.sampled.s_mae_m | 0.02457 | 0.0193 |
| close.1s.sampled.s_bias_m | -0.007221 | -0.004148 |
| close.1s.sampled.d_mae_m | 0.02984 | 0.03419 |
| close.1s.sampled.d_p90_abs_m | 0.08509 | 0.113 |
| close.1s.sampled.s_coverage_2std | 0.9611 | 0.9917 |
| close.1s.sampled.d_coverage_2std | 0.9861 | 0.9944 |
| close.1s.sampled.std_s_median_m | 0.03477 | 0.01123 |
| close.1s.sampled.std_d_median_m | 0.01303 | 0.02988 |
| close.1s.sampled.d_within_sample_range | 0.9708 | 0.9805 |
| close.1s.mean.s_mae_m | 0.02288 | 0.01588 |
| close.1s.mean.s_bias_m | -0.00405 | 0.0008301 |
| close.1s.mean.d_mae_m | 0.02401 | 0.02656 |
| close.1s.mean.d_p90_abs_m | 0.0643 | 0.07383 |
| close.samples_switched_to_constant_share | 0.04406 | 0.04501 |
| old.used | 224 | 224 |
| old.0.5s.sampled.s_mae_m | 0.02471 | 0.01276 |
| old.0.5s.sampled.s_bias_m | -0.006172 | -0.001194 |
| old.0.5s.sampled.d_mae_m | 0.01396 | 0.01561 |
| old.0.5s.sampled.d_p90_abs_m | 0.03759 | 0.03729 |
| old.0.5s.sampled.s_coverage_2std | 0.7723 | 0.8705 |
| old.0.5s.sampled.d_coverage_2std | 0.9509 | 0.9777 |
| old.0.5s.sampled.std_s_median_m | 0.01539 | 0.006922 |
| old.0.5s.sampled.std_d_median_m | 0.01114 | 0.02312 |
| old.0.5s.sampled.d_within_sample_range | 0.9241 | 0.9777 |
| old.0.5s.mean.s_mae_m | 0.02493 | 0.0143 |
| old.0.5s.mean.s_bias_m | -0.004582 | -0.001095 |
| old.0.5s.mean.d_mae_m | 0.01305 | 0.01399 |
| old.0.5s.mean.d_p90_abs_m | 0.03865 | 0.03605 |
| old.1s.sampled.s_mae_m | 0.07037 | 0.03882 |
| old.1s.sampled.s_bias_m | -0.005362 | 0.002868 |
| old.1s.sampled.d_mae_m | 0.0186 | 0.02621 |
| old.1s.sampled.d_p90_abs_m | 0.04914 | 0.06934 |
| old.1s.sampled.s_coverage_2std | 0.6964 | 0.8304 |
| old.1s.sampled.d_coverage_2std | 0.9598 | 0.9777 |
| old.1s.sampled.std_s_median_m | 0.04671 | 0.01517 |
| old.1s.sampled.std_d_median_m | 0.0152 | 0.04103 |
| old.1s.sampled.d_within_sample_range | 0.942 | 0.9643 |
| old.1s.mean.s_mae_m | 0.07305 | 0.03891 |
| old.1s.mean.s_bias_m | -0.002667 | 0.005304 |
| old.1s.mean.d_mae_m | 0.01469 | 0.02064 |
| old.1s.mean.d_p90_abs_m | 0.04029 | 0.04941 |
| old.samples_switched_to_constant_share | 0.01196 | 0.02589 |
