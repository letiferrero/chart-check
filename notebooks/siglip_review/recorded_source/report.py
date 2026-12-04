"""Export measured results as compact CSV tables and standalone figures."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import OUT, copy_to_drive


def main():
    assert (OUT/'final_test/COMPLETE.json').exists(), 'Do not publish test comparisons before both selected models finish.'
    destination=OUT/'report'; destination.mkdir(exist_ok=True)
    comparison=[]; per_category=[]
    for mode in ['frozen','finetuned']:
        result=json.loads((OUT/'final_test'/f'{mode}_metrics.json').read_text())
        b=result['binary']; c=result['categories_on_true_misleading']; pipeline=result['whole_pipeline']
        comparison.append({'model':mode,'binary_accuracy':b['accuracy'],'binary_balanced_accuracy':b['balanced_accuracy'],
           'binary_macro_f1':b['macro_f1'],'binary_precision_misleading':b['positive_precision'],
           'binary_recall_misleading':b['positive_recall'],'binary_f1_misleading':b['positive_f1'],
           'binary_roc_auc':b['roc_auc'],'binary_average_precision':b['pr_auc_average_precision'],
           'category_macro_f1':c['macro_f1_all_12'],'category_macro_precision':c['macro_precision_all_12'],
           'category_macro_recall':c['macro_recall_all_12'],'category_micro_f1':c['micro_f1'],
           'category_hit_at_1':c['hit_at_1'],'category_hit_at_2_any_on_multiple_labels':c['hit_at_2_any_on_at_least_two_labels'],
           'category_both_correct_at_2_on_two_labels':c['both_correct_at_2_on_exactly_two_labels'],
           'pipeline_hit_at_1':pipeline['hit_at_1'],'pipeline_macro_f1':pipeline['macro_f1_all_12']})
        per_category.extend(dict(row,model=mode) for row in c['per_category'])
    pd.DataFrame(comparison).to_csv(destination/'test_model_comparison.csv',index=False)
    pd.DataFrame(per_category).to_csv(destination/'test_category_comparison.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex='col',layout='constrained')
    for col,mode in enumerate(['frozen','finetuned']):
        history=pd.DataFrame(json.loads((OUT/mode/'history.json').read_text()))
        best=json.loads((OUT/mode/'COMPLETE.json').read_text())['best_epoch']
        axes[0,col].plot(history.epoch,history.real_binary_macro_f1,label='Real validation')
        synthetic=history.synthetic_binary_macro_f1
        diagnostic=OUT/mode/'synthetic_validation_by_epoch.json'
        if diagnostic.exists():
            saved=json.loads(diagnostic.read_text())
            synthetic=[saved[str(epoch)]['binary']['macro_f1'] for epoch in history.epoch]
        axes[0,col].plot(history.epoch,synthetic,label='Synthetic validation')
        axes[1,col].plot(history.epoch,history.real_category_macro_f1,label='Real validation')
        for ax in axes[:,col]:
            ax.axvline(best,color='0.45',linestyle='--',label=f'Selected epoch {best}')
            ax.set_ylim(0,1); ax.grid(alpha=.2); ax.legend(fontsize=8)
        axes[0,col].set_title('Frozen SigLIP' if mode=='frozen' else 'Fine-tuned final SigLIP block')
        axes[1,col].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Binary macro-F1')
    axes[1,0].set_ylabel('Category macro-F1, true misleading images')
    fig.savefig(destination/'validation_curves.png',dpi=180)
    plt.close(fig)
    for file in destination.iterdir():
        if file.is_file(): copy_to_drive(file)
    print(pd.DataFrame(comparison).to_string(index=False),flush=True)
    print('Final report tables and figures verified on shared Drive.',flush=True)


if __name__=='__main__': main()
