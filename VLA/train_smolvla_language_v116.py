"""Evaluate the deployed SmolVLA language stack and fit a text-only catalog head."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from train_full_chain_v1 import Encoder

NAMES = ("阿昔洛韦乳膏", "红霉素软膏", "丁酸氢化可的松乳膏", "需要确认")
PROMPT = "从药品目录选一个药名，只输出完整药名。信息不足或指向其他药时只输出需要确认。目录："
HOLDOUT = {
    "错字": [("帮我把阿夕洛唯乳高拿来",0),("给我红梅速软膏",1),("帮忙拿丁蒜氢化可得松乳膏",2),
            ("抓阿西洛维乳膏",0),("请取红煤素软膏",1),("丁酸氢化可的凇乳膏",2)],
    "缺字与口语": [("把那个红什么软膏拿给我",1),("我想要丁酸打头的那支",2),
                 ("帮我拿阿西什么维乳膏",0),("盒上好像写着洛韦",0),
                 ("红霉素那管可以给我吗",1),("要氢化可的松的那支乳膏",2)],
    "应确认": [("帮我夹左边那盒",3),("拿乳膏就行",3),("给我阿莫西林胶囊",3),
               ("红霉素软膏还是阿昔洛韦乳膏都行",3),("给我丁酸莫米松乳膏",3),
               ("别拿红霉素软膏",3),("拿红色药盒",3),("抓红霉素眼膏",3),
               ("我要阿昔洛韦片",3),("不要阿昔洛韦乳膏，停一下",3)],
}
VALIDATION = [
    ("阿曦洛韦乳膏递一下",0), ("这里的红霉苏软膏",1), ("氢化可的松乳膏拿来",2),
    ("红霉素片",3), ("左边第一盒",3), ("暂时别取丁酸氢化可的松乳膏",3),
    ("取阿昔那盒",0), ("请拿红霉素软膏来",1), ("麻烦拿一份丁酸乳膏",2),
]


def dataset():
    templates = ("取{}", "帮我找一下{}", "请把{}给我", "我要{}", "{}在哪里", "麻烦把{}夹起来",
                 "要一盒{}", "可以拿一下{}吗", "{}，谢谢", "先帮忙找{}", "药是{}")
    variants = [
        ("阿昔洛韦乳膏","阿昔洛韦","阿昔","洛韦乳膏","阿希络韦乳膏","阿昔洛伟乳膏","阿什么乳膏","阿昔某某乳膏"),
        ("红霉素软膏","红霉素","红霉软膏","红霉苏软膏","红每素软膏","红霉那一盒","红某某软膏","红啥软膏"),
        ("丁酸氢化可的松乳膏","丁酸氢化可的松","丁酸那盒","丁酸乳膏","丁酸氢化可地松乳膏",
         "氢化可的松","丁酸开头那盒","丁酸啥乳膏"),
        ("乳膏","药盒","蓝色包装","贴片","青霉素","莫匹罗星软膏","维生素B2片","阿昔洛韦胶囊",
         "红霉素肠溶片","氢化可的松注射液","两种随便","药膏","左边的"),
    ]
    train = [(template.format(item), key) for key, items in enumerate(variants)
             for item in items for template in templates]
    for name in NAMES[:3]:
        train.extend((phrase.format(name), 3) for phrase in
                     ("不要{}", "停止，别取{}", "取消{}", "别夹{}", "不要拿{}", "别给我{}"))
    for a in NAMES[:3]:
        for b in NAMES[:3]:
            if a != b:
                train.extend([(f"{a}和{b}任选",3), (f"要{a}还是{b}我没想好",3)])
    return sorted(set(train))


def pack(tokenizer, texts):
    return tokenizer(texts, padding=True, return_tensors="pt").to("cuda")


@torch.inference_mode()
def representations(model, tokenizer, texts):
    outputs = []
    for start in range(0, len(texts), 32):
        batch = pack(tokenizer, texts[start:start+32])
        ids, mask = batch["input_ids"], batch["attention_mask"].bool()
        features = model.model.text_model(**batch, use_cache=False).last_hidden_state.float()
        embed = model.get_input_embeddings()(ids).float()
        def pool(value):
            return (value * mask[...,None]).sum(1) / mask.sum(1, keepdim=True)
        outputs.append(torch.cat([pool(features), pool(embed)], dim=1))
    return torch.cat(outputs).clone()


def report(predictions):
    total = sum(len(rows) for rows in predictions.values())
    hits = sum(row["expected"] == row["answer"] for rows in predictions.values() for row in rows)
    wrong_drug = sum(row["answer"] in NAMES[:3] and row["expected"] != row["answer"]
                     for rows in predictions.values() for row in rows)
    return {"correct": hits, "total": total, "wrong_drug": wrong_drug, "cases": predictions}


def make_head(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                         nn.GELU(), nn.Dropout(.15), nn.Linear(128, len(NAMES))).cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predict", nargs="+", help="Run saved text-only weights on one or more requests")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.predict:
        args.output.mkdir(parents=True, exist_ok=False)
    model_path = args.root / "models/latest/smolvla-medarm"
    encoder = Encoder(model_path, args.root / "models/smolvlm2-4cde9d2")
    model = encoder.vision.vlm.float().eval()
    processor = encoder.vision.processor
    tokenizer = processor.tokenizer
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    if args.predict:
        weights = load_file(args.output / "language_head.safetensors")
        head = make_head(weights["0.weight"].numel())
        head.load_state_dict(weights)
        head.eval()
        with torch.inference_mode():
            encoded = representations(model, tokenizer, args.predict)
            predictions = head(encoded).argmax(1).tolist()
        for instruction, label in zip(args.predict, predictions):
            print(json.dumps({"instruction": instruction, "answer": NAMES[label]}, ensure_ascii=False))
        return
    test = [item for rows in HOLDOUT.values() for item in rows]
    prompts = [processor.apply_chat_template(
        [{"role":"user","content":[{"type":"text","text":PROMPT+"、".join(NAMES[:3])+"。指令："+text}]}],
        add_generation_prompt=True) for text, _ in test]
    raw = []
    with torch.inference_mode():
        for group in range(0,len(prompts),8):
            batch = pack(tokenizer,prompts[group:group+8])
            ys = model.generate(**batch, max_new_tokens=20, do_sample=False, use_cache=False)
            raw.extend(tokenizer.batch_decode(ys[:,batch["input_ids"].shape[1]:],skip_special_tokens=True))
    def results(answers):
        offset = 0
        result = {}
        for name, rows in HOLDOUT.items():
            result[name] = [{"text": text, "expected": NAMES[y], "answer": answers[offset+i]}
                            for i,(text,y) in enumerate(rows)]
            offset += len(rows)
        return report(result)
    base = results([answer.strip().strip("。") for answer in raw])
    print("base",base["correct"],base["total"],raw[:4],flush=True)
    (args.output/"base.json").write_text(json.dumps(base,ensure_ascii=False,indent=2),encoding="utf8")

    train = dataset()
    assert not ({s for s,_ in train} & {s for s,_ in test+VALIDATION})
    enc = [representations(model,tokenizer,[s for s,_ in split]).clone()
           for split in (train,VALIDATION,test)]
    labels = [torch.tensor([y for _,y in split],device="cuda") for split in (train,VALIDATION)]
    torch.manual_seed(71)
    head = make_head(enc[0].shape[1])
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.02)
    best = None
    for epoch in range(1,61):
        head.train()
        for indices in torch.randperm(len(train),device="cuda").split(32):
            loss = nn.functional.cross_entropy(head(enc[0][indices]),labels[0][indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            val = head(enc[1]).argmax(1)
            bad = ((val!=labels[1]) & (val!=3)).sum().item()
            key = ((val==labels[1]).sum().item()-bad,bad*-1)
        if best is None or key>best[0]:
            best = key,epoch,{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best[2])
    with torch.inference_mode():
        predictions = results([NAMES[i] for i in head(enc[2]).argmax(1).tolist()])
    save_file(best[2],args.output/"language_head.safetensors")
    info = {"train_items":len(train),"validation_items":len(VALIDATION),"epoch":best[1],
            "input_width":enc[0].shape[1],"base":base,"trained":predictions}
    (args.output/"evaluation.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    print("trained",predictions["correct"],predictions["total"],"wrong drug",predictions["wrong_drug"],flush=True)


if __name__ == "__main__":
    main()
