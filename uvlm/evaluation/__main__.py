"""
U-VLM Evaluation Entry Point

Usage:
    # Evaluate classification
    uvlm_evaluate cls \
        --gt-csv /path/to/ground_truth.csv \
        --pred-csv /path/to/predictions.csv \
        --output-dir /path/to/output

    # Evaluate report generation (BLEU only)
    uvlm_evaluate report \
        --gt-csv /path/to/ground_truth.csv \
        --pred-csv /path/to/predictions.csv \
        --output-dir /path/to/output

    # Evaluate report generation with report-level F1
    uvlm_evaluate report \
        --gt-csv /path/to/ground_truth.csv \
        --pred-csv /path/to/predictions.csv \
        --f1-extractor deepseek \
        --output-dir /path/to/output

    # Evaluate segmentation
    uvlm_evaluate seg \
        --gt-csv /path/to/ground_truth.csv \
        --predictions /path/to/predictions.json \
        --output-dir /path/to/output
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description='U-VLM Evaluation')
    parser.add_argument('task', type=str, choices=['cls', 'seg', 'report'],
                        help='Evaluation task type')
    parser.add_argument('--gt-csv', type=str, required=True,
                        help='Path to ground truth CSV')
    parser.add_argument('--pred-csv', type=str,
                        help='Path to predictions CSV (for cls/report tasks)')
    parser.add_argument('--predictions', type=str,
                        help='Path to predictions.json (for seg task)')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--id-col', type=str, default='series_id',
                        help='ID column name')
    parser.add_argument('--cls-columns', nargs='+',
                        help='Classification column names')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Binarization threshold for classification')
    parser.add_argument('--gt-report-col', type=str, default='report',
                        help='GT report column name')
    parser.add_argument('--pred-report-col', type=str, default='generated_report',
                        help='Predicted report column name')
    parser.add_argument('--num-classes', type=int, default=None,
                        help='Segmentation classes including background; inferred if omitted')
    parser.add_argument('--f1-extractor', type=str, default='none',
                        choices=['none', 'radbert', 'deepseek'],
                        help='Report-level F1 label extractor')
    parser.add_argument('--radbert-checkpoint', type=str,
                        help='Path to RadBertClassifier.pth')
    parser.add_argument('--radbert-base', type=str,
                        help='Path to the RoBERTa base model directory')
    parser.add_argument('--radbert-device', type=str, default=None,
                        help='Device for RadBERT, e.g. cuda:0 or cpu')
    parser.add_argument('--llm-model', type=str, default='deepseek-chat',
                        help='DeepSeek model name for label extraction')
    parser.add_argument('--llm-base-url', type=str, default=None,
                        help='DeepSeek API base URL; defaults to DEEPSEEK_BASE_URL')
    parser.add_argument('--llm-temperature', type=float, default=0.0,
                        help='DeepSeek temperature for label extraction')
    parser.add_argument('--max-workers', type=int, default=8,
                        help='Parallel workers for DeepSeek label extraction')
    parser.add_argument('--no-bleu', action='store_true',
                        help='Skip BLEU when report-level F1 is requested')

    args = parser.parse_args()

    from uvlm.evaluation.evaluate import evaluate_seg, evaluate_cls, evaluate_report

    if args.task == 'seg':
        if not args.predictions:
            parser.error("--predictions is required for seg task")
        evaluate_seg(args.predictions, args.gt_csv, args.output_dir, args.id_col,
                     args.num_classes)
    elif args.task == 'cls':
        if not args.pred_csv:
            parser.error("--pred-csv is required for cls task")
        evaluate_cls(args.gt_csv, args.pred_csv, args.output_dir, args.id_col,
                     args.cls_columns, args.threshold)
    elif args.task == 'report':
        if not args.pred_csv:
            parser.error("--pred-csv is required for report task")
        if args.f1_extractor == 'none':
            evaluate_report(args.gt_csv, args.pred_csv, args.output_dir, args.id_col,
                            args.gt_report_col, args.pred_report_col)
        else:
            from uvlm.evaluation.report_f1 import evaluate_report_f1
            evaluate_report_f1(
                args.gt_csv,
                args.pred_csv,
                args.output_dir,
                id_col=args.id_col,
                gt_report_col=args.gt_report_col,
                pred_report_col=args.pred_report_col,
                extractor=args.f1_extractor,
                threshold=args.threshold,
                radbert_checkpoint=args.radbert_checkpoint,
                radbert_base=args.radbert_base,
                radbert_device=args.radbert_device,
                llm_model=args.llm_model,
                llm_base_url=args.llm_base_url,
                llm_temperature=args.llm_temperature,
                max_workers=args.max_workers,
                compute_bleu=not args.no_bleu,
            )

    print("Done!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
