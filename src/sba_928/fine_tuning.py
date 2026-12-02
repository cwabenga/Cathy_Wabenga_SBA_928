import csv
import re
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class Seq2SeqMarketDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_in: int = 128, max_out: int = 128):
        self.records = records
        self.tokenizer = tokenizer
        self.max_in = max_in
        self.max_out = max_out

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        item = self.records[idx]
        model_in = self.tokenizer(
            item["input_text"], max_length=self.max_in, padding="max_length", truncation=True, return_tensors="pt"
        )
        labels = self.tokenizer(
            text_target=item["target_text"], max_length=self.max_out, padding="max_length", truncation=True, return_tensors="pt"
        ).input_ids.squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": model_in.input_ids.squeeze(0),
            "attention_mask": model_in.attention_mask.squeeze(0),
            "labels": labels,
        }


def _token_f1(pred: str, ref: str) -> float:
    p_toks = set(re.findall(r"[a-z0-9.]+", pred.lower()))
    r_toks = set(re.findall(r"[a-z0-9.]+", ref.lower()))
    if not p_toks or not r_toks:
        return 0.0
    common = len(p_toks & r_toks)
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return round((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0, 4)


def _has_limitation_note(text: str) -> bool:
    keywords = ("missing", "required", "needed", "cannot", "absent", "not recorded", "limit")
    low = text.lower()
    return any(k in low for k in keywords)


def evaluate_generator(model, tokenizer, test_records: list[dict], device: torch.device, out_csv: str) -> dict:
    model.eval()
    rows = []
    with torch.no_grad():
        for idx, item in enumerate(test_records, 1):
            enc = tokenizer(item["input_text"], return_tensors="pt", truncation=True, max_length=128).to(device)
            gen_ids = model.generate(**enc, max_new_tokens=96, num_beams=2)
            pred_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
            f1 = _token_f1(pred_text, item["target_text"])
            lim = _has_limitation_note(pred_text)
            rows.append({
                "test_id": f"T{idx:02d}",
                "category": item["category"],
                "prompt": item["input_text"],
                "reference_response": item["target_text"],
                "generated_response": pred_text,
                "token_overlap_f1": f1,
                "flags_data_limitation": lim,
            })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_f1 = round(sum(r["token_overlap_f1"] for r in rows) / len(rows), 4)
    lim_rate = round((sum(1 for r in rows if r["flags_data_limitation"]) / len(rows)) * 100, 1)
    return {"avg_token_f1": avg_f1, "limitation_awareness_pct": lim_rate, "predictions": rows}
def run_generative_flan_t5_finetuning(splits: dict, epochs: int = 6, batch_size: int = 8, lr: float = 3e-4) -> dict:
    """Fine-tune google/flan-t5-small on 48 train pairs, track val loss on 12 pairs, and score on 12 test pairs."""
    model_name = "google/flan-t5-small"
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    baseline_eval = evaluate_generator(model, tokenizer, splits["test"], device, "results/baseline_results.csv")

    train_loader = DataLoader(Seq2SeqMarketDataset(splits["train"], tokenizer), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Seq2SeqMarketDataset(splits["validation"], tokenizer), batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            optimizer.step()
            tr_loss += out.loss.item()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                va_loss += out.loss.item()

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss / max(len(train_loader), 1), 4),
            "validation_loss": round(va_loss / max(len(val_loader), 1), 4),
        })

    with open("results/training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "validation_loss"])
        writer.writeheader()
        writer.writerows(history)

    save_dir = Path("models/flan-t5-market-research")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    finetuned_eval = evaluate_generator(model, tokenizer, splits["test"], device, "results/fine_tuned_results.csv")

    return {
        "model_name": model_name,
        "device": str(device),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_size": len(splits["train"]),
        "validation_size": len(splits["validation"]),
        "test_size": len(splits["test"]),
        "training_history": history,
        "baseline_test_metrics": {"avg_token_f1": baseline_eval["avg_token_f1"], "limitation_awareness_pct": baseline_eval["limitation_awareness_pct"]},
        "finetuned_test_metrics": {"avg_token_f1": finetuned_eval["avg_token_f1"], "limitation_awareness_pct": finetuned_eval["limitation_awareness_pct"]},
        "sample_comparisons": [
            {
                "test_id": b["test_id"],
                "category": b["category"],
                "prompt": b["prompt"],
                "reference": b["reference_response"],
                "before_finetuning": b["generated_response"],
                "after_finetuning": ft["generated_response"],
            }
            for b, ft in zip(baseline_eval["predictions"][:4], finetuned_eval["predictions"][:4])
        ],
    }
