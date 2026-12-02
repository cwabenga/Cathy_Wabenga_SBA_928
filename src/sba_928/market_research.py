import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from sba_928.data_preparation import (
	build_curated_prompts_and_splits,
	fetch_and_summarize_public_retail_dataset,
)
from sba_928.fine_tuning import run_generative_flan_t5_finetuning
from sba_928.prompt_and_bias import (
	run_controlled_prompt_experiment,
	run_counterfactual_bias_audit,
)


class RouterDataset(Dataset):
	def __init__(self, texts: list[str], labels: list[int], tokenizer):
		self.enc = tokenizer(
			texts, padding=True, truncation=True, max_length=64, return_tensors="pt"
		)
		self.labels = torch.tensor(labels, dtype=torch.long)

	def __len__(self) -> int:
		return len(self.labels)

	def __getitem__(self, idx: int) -> dict:
		return {
			"input_ids": self.enc["input_ids"][idx],
			"attention_mask": self.enc["attention_mask"][idx],
			"labels": self.labels[idx],
		}


def run_supplementary_distilbert_router() -> dict:
	"""Train a three-class query router and evaluate it on 15 held-out queries."""
	label_names = ["Consumer Behavior", "Market Trends", "Competitor Analysis"]
	train_pairs = [
		("Why do shoppers abandon online carts before checkout?", 0),
		("How does shipping cost affect repeat buyer frequency?", 0),
		("What drives customer loyalty program enrollment?", 0),
		("Analyze guest checkout vs account registration behavior.", 0),
		("How do discount coupons influence basket size?", 0),
		("Examine return rates among first-time online buyers.", 0),
		("Forecast Q4 holiday demand for homeware gifts.", 1),
		("Analyze year-over-year e-commerce growth across Europe.", 1),
		("How is inflation shifting consumer spending toward essentials?", 1),
		("Track seasonal demand spikes in December retail orders.", 1),
		("Evaluate cross-border online retail expansion trends.", 1),
		("Measure sustainable giftware demand growth.", 1),
		("Compare pricing tiers across three competing online retailers.", 2),
		("Benchmark our free-shipping threshold against rival stores.", 2),
		("Analyze competitor loyalty rewards and subscription perks.", 2),
		("Evaluate rival product bundling and holiday promotions.", 2),
		("Compare delivery speed guarantees among top giftware competitors.", 2),
		("Assess competitor market positioning in mid-market home decor.", 2),
	]
	test_pairs = [
		("How often do repeat buyers reorder within 30 days?", 0),
		("What checkout friction causes customers to drop orders?", 0),
		("Do free returns increase customer purchase confidence?", 0),
		("Analyze impulse gift buying among weekend shoppers.", 0),
		("How do personalized emails affect customer retention?", 0),
		("What macroeconomic trends are shaping online retail in 2026?", 1),
		("Analyze monthly revenue growth from October to December.", 1),
		("How is mobile commerce share growing across international markets?", 1),
		("Evaluate post-holiday Q1 demand contraction patterns.", 1),
		("Identify emerging product categories in eco-friendly home goods.", 1),
		("Compare competitor unit prices on top-selling ceramic mugs.", 2),
		("How do rival marketplaces structure bulk wholesale discounts?", 2),
		("Benchmark our average order value against competing gift shops.", 2),
		("Analyze rival brand positioning in sustainable homeware.", 2),
		("Compare competitor customer service response times and return policies.", 2),
	]

	tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
	# Encoder weights are pretrained; the three-class classification head is newly initialized.
	model = AutoModelForSequenceClassification.from_pretrained(
		"distilbert-base-uncased", num_labels=3
	)

	tr_loader = DataLoader(
		RouterDataset([t for t, _ in train_pairs], [y for _, y in train_pairs], tok),
		batch_size=6,
		shuffle=True,
	)
	opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

	model.train()
	for _ in range(8):
		for batch in tr_loader:
			opt.zero_grad()
			loss = model(
				input_ids=batch["input_ids"],
				attention_mask=batch["attention_mask"],
				labels=batch["labels"],
			).loss
			loss.backward()
			opt.step()

	model.eval()
	test_texts = [text for text, _ in test_pairs]
	y_true = [label for _, label in test_pairs]
	with torch.no_grad():
		logits = model(
			**tok(
				test_texts,
				padding=True,
				truncation=True,
				max_length=64,
				return_tensors="pt",
			)
		).logits
		y_pred = torch.argmax(logits, dim=-1).tolist()

	acc = round(accuracy_score(y_true, y_pred), 4)
	prec, rec, f1, _ = precision_recall_fscore_support(
		y_true, y_pred, average=None, zero_division=0
	)
	_, _, macro_f1, _ = precision_recall_fscore_support(
		y_true, y_pred, average="macro", zero_division=0
	)
	cm = confusion_matrix(y_true, y_pred).tolist()

	out = {
		"note": "Supplementary query-routing classifier; classification head randomly initialized before 8-epoch fine-tuning.",
		"test_set_size": len(y_true),
		"accuracy": acc,
		"macro_f1": round(float(macro_f1), 4),
		"per_class_metrics": {
			label_names[i]: {
				"precision": round(float(prec[i]), 4),
				"recall": round(float(rec[i]), 4),
				"f1": round(float(f1[i]), 4),
			}
			for i in range(3)
		},
		"confusion_matrix": cm,
	}
	Path("results/classifier_evaluation.json").write_text(
		json.dumps(out, indent=2), encoding="utf-8"
	)
	return out


def run_sba_928() -> None:
	print("1/5 Fetching & summarizing public UCI Online Retail dataset...")
	summary = fetch_and_summarize_public_retail_dataset()
	splits = build_curated_prompts_and_splits(summary)

	print("2/5 Running Phase 1 controlled prompt improvement experiment (Groq)...")
	prompt_exp = run_controlled_prompt_experiment(summary)

	print("3/5 Running Phase 2A generative fine-tuning (google/flan-t5-small)...")
	gen_ft = run_generative_flan_t5_finetuning(splits)

	print("4/5 Running Phase 2B supplementary DistilBERT query-router evaluation...")
	cls_eval = run_supplementary_distilbert_router()

	print("5/5 Running counterfactual bias & fairness audit (Groq)...")
	fairness = run_counterfactual_bias_audit(summary)

	full_report = {
		"dataset_summary": summary,
		"prompt_improvement_experiment": prompt_exp,
		"generative_flan_t5_finetuning": gen_ft,
		"supplementary_distilbert_router": cls_eval,
		"bias_and_fairness_audit": fairness,
	}
	Path("results/sba_928_full_results.json").write_text(
		json.dumps(full_report, indent=2), encoding="utf-8"
	)

	print("\n=== DATASET SUMMARY ===")
	print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=2))
	print("\n=== FLAN-T5-SMALL TRAINING & VALIDATION HISTORY ===")
	print(json.dumps(gen_ft["training_history"], indent=2))
	print("\n=== FLAN-T5-SMALL BEFORE vs AFTER TEST METRICS ===")
	print(
		json.dumps(
			{
				"baseline": gen_ft["baseline_test_metrics"],
				"fine_tuned": gen_ft["finetuned_test_metrics"],
			},
			indent=2,
		)
	)
	print("\n=== SUPPLEMENTARY DISTILBERT ROUTER (15 TEST QUERIES) ===")
	print(
		json.dumps(
			{
				"accuracy": cls_eval["accuracy"],
				"macro_f1": cls_eval["macro_f1"],
				"confusion_matrix": cls_eval["confusion_matrix"],
			},
			indent=2,
		)
	)


if __name__ == "__main__":
	run_sba_928()
