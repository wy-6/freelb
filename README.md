# FreeLB BERT AG News Robustness Evaluation

本项目用于在 AG News 上训练基于 BERT 的 FreeLB 防御模型，并使用 TextFooler、TextBugger 做攻击鲁棒性评估。

## 环境安装

建议使用 Python 3.10 或 3.11。

```powershell
pip install -r requirements.txt
```

如果要在 T4 上跑，请先安装匹配 CUDA 的 PyTorch，再安装其余依赖。

## 数据设置

脚本会从 Hugging Face `ag_news` 自动下载数据，并按随机种子打乱：

- 训练集：默认取 `20000`
- 测试集：默认取 `7000`
- 攻击评估集：默认从打乱后的测试子集取前 `1000`

可通过命令行参数调整，默认随机种子为 `42`。

## CPU 小样本跑通

先训练一个极小样本模型，验证 FreeLB 训练流程：

```powershell
python scripts/train_freelb_agnews.py --device cpu --smoke_test --output_dir outputs/freelb-bert-agnews-smoke
```

再跑攻击流程。CPU 上攻击较慢，`--smoke_test` 默认只攻击 4 条样本：

```powershell
python scripts/attack_eval_agnews.py --device cpu --smoke_test --model_dir outputs/freelb-bert-agnews-smoke --attack_method all
```

## T4 全量训练

```powershell
python scripts/train_freelb_agnews.py `
  --device cuda `
  --train_samples 20000 `
  --test_samples 7000 `
  --attack_samples 1000 `
  --epochs 3 `
  --batch_size 16 `
  --lr 2e-5 `
  --freelb_steps 3 `
  --adv_lr 0.1 `
  --adv_eps 0.1 `
  --adv_init_mag 0.05 `
  --output_dir outputs/freelb-bert-agnews
```

显存不足时可降低 `--batch_size`。想快速试跑 GPU 可加 `--max_train_steps 10`。

## 攻击评估

分别运行 TextFooler 和 TextBugger：

```powershell
python scripts/attack_eval_agnews.py --device cuda --model_dir outputs/freelb-bert-agnews --attack_method textfooler
python scripts/attack_eval_agnews.py --device cuda --model_dir outputs/freelb-bert-agnews --attack_method textbugger
```

也可以一次跑两个：

```powershell
python scripts/attack_eval_agnews.py --device cuda --model_dir outputs/freelb-bert-agnews --attack_method all
```

攻击日志输出到 `outputs/attacks`，文件名格式为：

```text
textfooler-20260501-224500.txt
textbugger-20260501-224800.txt
```

## 主要参数

- `--device cpu|cuda`：控制使用 CPU 或 GPU。
- `--smoke_test`：覆盖为小样本设置，用于先跑通流程。
- `--train_samples`：训练样本数，默认 `20000`。
- `--test_samples`：测试样本数，默认 `7000`。
- `--attack_samples`：攻击评估样本数，默认 `1000`。
- `--freelb_steps`：FreeLB 内部扰动更新步数。
- `--adv_lr`：扰动上升步长。
- `--adv_eps`：扰动 L2 范数约束。
- `--adv_init_mag`：初始扰动幅度。
- `--query_budget`：攻击查询预算，`0` 表示使用 TextAttack 默认设置。
