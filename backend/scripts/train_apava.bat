@echo off
pushd "%~dp0.."

echo ============================================================
echo Starting LEAD Training Pipeline on L200 (APAVA Dataset)
echo ============================================================

.\.venv\Scripts\python.exe training\lead_eeg\run.py ^
  --method LEADv2 ^
  --task_name supervised ^
  --is_training 1 ^
  --root_path ..\resources\data\eeg\ ^
  --model_id S-APAVA-Run ^
  --model LEADv2 ^
  --data MultiDatasets ^
  --training_datasets APAVA ^
  --testing_datasets APAVA ^
  --e_layers 4 ^
  --batch_size 64 ^
  --n_heads 4 ^
  --d_model 128 ^
  --d_ff 256 ^
  --patch_len 50 ^
  --stride 50 ^
  --sampling_rate_list 200,100,50 ^
  --montage_name standard_1005 ^
  --channel_names C3,C4,F3,F4,F7,F8,Fp1,Fp2,O1,O2,P3,P4,T7,T8,P7,P8 ^
  --classify_choice multi_class ^
  --cross_val fixed ^
  --des 'Exp' ^
  --itr 1 ^
  --learning_rate 0.0001 ^
  --train_epochs 20 ^
  --patience 5 ^
  --num_workers 0

echo ============================================================
echo Training finished!
echo Trained weights saved in: backend\checkpoints\
echo Evaluation scores saved in: backend\results\
echo ============================================================
popd
pause
