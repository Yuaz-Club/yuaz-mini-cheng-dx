"""
Yuaz-mini-Cheng DX 1B - 本地 CPU 推理脚本

支持三种量化格式：
  FP32 - 最高精度 (3.7GB)
  FP16 - 推荐 (1.8GB)
  INT8 - 最小体积 (0.9GB)

用法：
  python infer.py                          # 默认 FP16
  python infer.py yuaz-1b-int8.pth         # 指定模型
  python infer.py yuaz-1b-fp32.pth 0.8     # 指定模型 + 温度
"""

import sys, os, torch, time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)  # 让 import model 能找到 model/ 目录

from model.config import YUAZConfig
from model.model import YUAZForCausalLM
from model.tokenizer import YUAZTokenizer

# 模型权重文件放到本目录，或指定路径
MODEL_DIR = BASE_DIR
TOK_PATH  = os.path.join(BASE_DIR, 'tokenizer')

# 支持的模型文件（自动检测）
DEFAULT_MODELS = [
    os.path.join(MODEL_DIR, 'yuaz-1b-fp16.pth'),
    os.path.join(MODEL_DIR, 'yuaz-1b-fp32.pth'),
    os.path.join(MODEL_DIR, 'yuaz-1b-int8.pth'),
]

# 1B 模型结构参数
MODEL_CONFIG = dict(
    hidden_size=1792,
    num_hidden_layers=28,
    num_attention_heads=28,
    num_key_value_heads=7,
    intermediate_size=4864,
    vocab_size=8192,
)


# ── 模型加载器 ─────────────────────────────────────────
def load_model(path, device='cpu'):
    """自动检测格式并加载模型权重到指定设备。"""
    name = os.path.basename(path).lower()
    print(f'Loading: {name}')

    t0 = time.time()
    raw = torch.load(path, map_location='cpu', weights_only=True)

    if 'model' not in raw:
        raise ValueError('Checkpoint missing "model" key')

    state = raw['model']
    first_key = list(state.keys())[0]
    first_val = state[first_key]

    # 判断格式：INT8 存的是 (tensor, scale) 元组
    if isinstance(first_val, (list, tuple)):
        print(f'  Format: INT8 (quantized)')
        # 解量化：对每个权重用 scale 还原
        print('  Dequantizing to FP32...')
        model_fp32 = {}
        for k, v in state.items():
            if isinstance(v, (list, tuple)):
                int8_data, scale = v
                model_fp32[k] = int8_data.float() / scale
            else:
                model_fp32[k] = v.float() if v.dtype in (torch.float16, torch.bfloat16) else v
        loaded_state = model_fp32
        actual_dtype = torch.float32
    else:
        # FP16 / FP32 / BF16
        dtype = first_val.dtype
        print(f'  Format: {dtype}')
        if dtype == torch.float16:
            # FP16 可直接用于 CPU，但部分算子只支持 FP32
            print('  Converting to FP32 for CPU compatibility...')
            loaded_state = {k: v.float() for k, v in state.items()}
            actual_dtype = torch.float32
        else:
            loaded_state = state
            actual_dtype = dtype

    # 创建模型
    config = YUAZConfig(**MODEL_CONFIG)
    model = YUAZForCausalLM(config)

    # 加载权重
    model.load_state_dict(loaded_state)
    model = model.eval()

    # 如果指定了 GPU，移到 GPU
    if device.startswith('cuda'):
        model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    mem = sum(p.numel() * p.element_size() for p in model.parameters())
    t1 = time.time()

    print(f'  Params: {n_params/1e6:.0f}M')
    print(f'  Memory: {mem/1024/1024/1024:.1f}GB ({actual_dtype})')
    print(f'  Device: {device}')
    print(f'  Loaded in {t1-t0:.1f}s')
    return model, config


# ── 推理函数 ───────────────────────────────────────────
@torch.no_grad()
def generate(model, tokenizer, prompt, max_new=60, temperature=1.0, device='cpu'):
    """生成回复。"""
    enc = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([enc['input_ids']], dtype=torch.long).to(device)
    past = None

    for _ in range(max_new):
        if past is None:
            out = model(input_ids=input_ids, use_cache=True)
        else:
            out = model(input_ids=input_ids[:, -1:], past_key_values=past, use_cache=True)

        logits = out.logits[:, -1, :] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)
        input_ids = torch.cat([input_ids, next_id], dim=1)
        past = out.past_key_values

        if next_id.item() == tokenizer.eos_token_id:
            break

    full = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
    return full[len(prompt):].strip()


# ── 交互式对话 ─────────────────────────────────────────
def interactive_loop(model, tokenizer, device):
    print('\n=== Yuaz-mini-Cheng DX 1B ===')
    print('Commands: /temp N  /help  /exit\n')

    temperature = 1.0
    while True:
        try:
            user = input('You: ').strip()
            if not user:
                continue

            if user == '/exit':
                break
            elif user == '/help':
                print('/temp N     - 设置温度 (0.1-2.0)')
                print('/model      - 显示模型信息')
                print('/exit       - 退出')
                continue
            elif user == '/model':
                n = sum(p.numel() for p in model.parameters())
                print(f'Params: {n/1e6:.0f}M')
                continue
            elif user.startswith('/temp'):
                try:
                    temperature = max(0.1, min(2.0, float(user.split()[1])))
                    print(f'Temperature = {temperature}')
                except:
                    print('/temp 0.1-2.0')
                continue

            t0 = time.time()
            response = generate(model, tokenizer, user, temperature=temperature, device=device)
            t1 = time.time()

            print(f'Bot ({t1-t0:.1f}s): {response}\n')

        except KeyboardInterrupt:
            print('\nBye!')
            break
        except Exception as e:
            print(f'Error: {e}')
            import traceback; traceback.print_exc()


# ── 主入口 ─────────────────────────────────────────────
def main():
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda'

    # 命令行参数：可指定模型路径和温度
    model_path = None
    if len(sys.argv) >= 2 and not sys.argv[1].startswith('/'):
        model_path = sys.argv[1]

    if not model_path:
        for p in DEFAULT_MODELS:
            if os.path.exists(p):
                model_path = p
                break

    if not model_path or not os.path.exists(model_path):
        print('错误：找不到模型文件！请确保以下文件之一存在：')
        for p in DEFAULT_MODELS:
            print(f'  {p}')
        print('或者指定路径: python infer.py <模型文件>')
        sys.exit(1)

    if not os.path.exists(TOK_PATH):
        print(f'错误：找不到分词器目录: {TOK_PATH}')
        sys.exit(1)

    # 加载
    tokenizer = YUAZTokenizer(tokenizer_dir=TOK_PATH)
    model, _ = load_model(model_path, device=device)

    # 对话
    interactive_loop(model, tokenizer, device)


if __name__ == '__main__':
    main()
