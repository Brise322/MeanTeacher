# 测试
python test_spines_compare.py --model_path ../model/DeepD3_UAMT_3D_v2/final_model.pth --original_model_path ../model/DeepD3_Original/original_model.pth --test_path ./data/test_images

# 分析
python slice_analysis.py --slices 8,13 --test_image ./data/test_images/x0.tif --output_path ./analysis_results

# 训练
python train_spines.py \  --labeled_dir ./data/labeled_images \  --unlabeled_dir ./data/unlabeled_images \
  --exp DeepD3_UAMT_3D_v2 \
  --max_iterations 200000 \
  --consistency 2.0 \
  --dendrite_weight 4.0 \
  --gpu mps