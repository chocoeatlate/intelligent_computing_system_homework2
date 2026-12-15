"""用本地 Qwen3-VL-8B-Instruct 回答一个关于图片的问题。"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
REVISION = (ROOT / "manifests/model-revision.txt").read_text().strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "data" / "example.png")
    parser.add_argument("--question", default="图中蓝色折线在哪一年达到最高点？只回答年份。")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / REVISION)
    parser.add_argument("--gpu", type=int, default=0, help="可见 CUDA 设备的编号")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    if not args.question.strip() or args.max_new_tokens < 1:
        parser.error("请输入非空问题，并将生成长度设为正整数。")
    if not 0 <= args.gpu < torch.cuda.device_count():
        parser.error("找不到指定的 CUDA 设备，请检查 --gpu。")
    torch.cuda.set_device(args.gpu)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("请使用支持 BF16 的 NVIDIA GPU。")
    if not any(args.model_dir.glob("*.safetensors")):
        parser.error("未找到权重。请先按 README 恢复权重，或用 --model-dir 指定完整模型目录。")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": args.question},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": args.gpu}, attn_implementation="sdpa",
    ).eval()
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens,
            do_sample=False, temperature=None, top_p=None, top_k=None,
        )
    answer_ids = output[0, inputs.input_ids.shape[1]:]
    print(processor.decode(answer_ids, skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
