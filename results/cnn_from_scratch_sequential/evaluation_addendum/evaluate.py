import io, json, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score, average_precision_score, confusion_matrix, hamming_loss)

def evaluate(archive, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    z=zipfile.ZipFile(archive)
    read=z.read
    js=lambda p: json.loads(read(p))
    sha=lambda p: hashlib.sha256(read(p)).hexdigest()
    def npz(p):
        with np.load(io.BytesIO(read(p)),allow_pickle=False) as a: return dict(a)
    s='stage1_synthetic/'; r='stage2_real/'; v=r+'diagnostics/'; t=r+'held_out_test/'
    f=js(r+'frozen_evaluation_protocol.json'); m=f['model']; cats=f['evaluation']['categories']; threshold=f['evaluation']['threshold']
    assert threshold==.5 and len(cats)==12
    assert sha(r+'frozen_evaluation_protocol.json')==read(r+'frozen_evaluation_protocol.sha256').decode().strip()
    for prefix,key in [(s,'stage1'),(r,'stage2')]: assert sha(prefix+'best_binary.weights.h5')==m[key+'_checkpoint_sha256']
    inf=js(t+'test_inference_summary.json'); assert inf['protocol_sha256']==sha(r+'frozen_evaluation_protocol.json') and inf['selected_checkpoint_sha256']==m['stage2_checkpoint_sha256'] and inf['selected_checkpoint_epoch']==m['stage2_selected_epoch']
    assert sha(t+'official_test_predictions.npz')==inf['predictions_sha256']
    test=npz(t+'official_test_predictions.npz'); ref=npz(t+'test_targets_and_ids.npz')
    for k in ref: np.testing.assert_array_equal(test[k],ref[k])
    assert hashlib.sha256(test['targets'].tobytes()).hexdigest()==inf['test_targets_sha256']
    assert hashlib.sha256(json.dumps(test['image_ids'].tolist(),ensure_ascii=False).encode()).hexdigest()==inf['test_ids_sha256']
    val=npz(v+'binary_evaluation/post_finetuning_predictions.npz'); orig=npz(v+'binary_evaluation/post_finetuning_predictions_original.npz')
    for k in orig: np.testing.assert_array_equal(val[k],orig[k])
    # Independently compare validation IDs with the archived image-level report.
    ids=pd.read_csv(io.BytesIO(read(v+'error_analysis/validation_image_level_analysis.csv')))
    np.testing.assert_array_equal(val['image_ids'],ids['image_id'].astype(str).to_numpy())
    assert not set(val['image_ids']) & set(test['image_ids'])
    stage1=js(s+'diagnostics/evaluation_results.json'); vb=js(v+'binary_evaluation/binary_evaluation_summary.json'); tb=js(t+'binary_evaluation/test_binary_evaluation_summary.json'); vc=js(v+'category_evaluation/category_evaluation_summary.json'); tc=js(t+'category_evaluation/test_category_evaluation_summary.json')
    assert vb['selected_checkpoint_sha256']==vc['selected_checkpoint_sha256']==m['stage2_checkpoint_sha256']
    assert stage1['selected_epoch']==m['stage1_selected_epoch']
    rows=[]; per=[]; ranks=[]; summaries={}
    for split,p,n,epoch,bref,cref,pref in [
        ('synthetic_validation',s+'diagnostics/validation_predictions.npz',1858,46,stage1['binary'],stage1['categories_on_true_misleading'],stage1['whole_pipeline']),
        ('real_validation',v+'binary_evaluation/post_finetuning_predictions.npz',395,31,vb['after_finetuning'],vc['global_metrics']['after']['conditional'],vc['global_metrics']['after']['pipeline']),
        ('held_out_real_test',t+'official_test_predictions.npz',500,31,tb['binary_metrics'],tc['conditional_metrics'],tc['pipeline_metrics'])]:
        a=npz(p); y=a['targets']; scores=a['probabilities']; assert y.shape==scores.shape==(n,13) and np.isin(y,[0,1]).all() and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
        if 'image_ids' in a: assert len(set(a['image_ids']))==n and a['categories'].tolist()==cats
        truth=y[:,1:].astype(bool); pos=y[:,0]==1; bp=scores[:,0]>=threshold; cp=scores[:,1:]>=threshold; pipe=cp&bp[:,None]
        assert np.array_equal(pos,truth.any(axis=1))
        for k,x in [('binary_predictions',bp),('category_predictions',cp),('pipeline_predictions',pipe)]: np.testing.assert_array_equal(a[k],x)
        pr,re,ff,_=precision_recall_fscore_support(pos,bp,labels=[0,1],zero_division=0)
        b=dict(accuracy=accuracy_score(pos,bp),balanced_accuracy=balanced_accuracy_score(pos,bp),precision=pr[1],recall=re[1],specificity=re[0],positive_f1=ff[1],negative_f1=ff[0],macro_f1=ff.mean(),macro_precision=pr.mean(),macro_recall=re.mean(),roc_auc=roc_auc_score(pos,scores[:,0]),average_precision=average_precision_score(pos,scores[:,0]),confusion_matrix=confusion_matrix(pos,bp,labels=[0,1]).tolist())
        def verify(new,old):
            for k in new.keys() & old.keys():
                if isinstance(old[k],(int,float,list)): np.testing.assert_allclose(new[k],old[k],atol=1e-8,rtol=1e-7,err_msg=k)
        verify(b,bref)
        row=dict(split=split,selected_epoch=epoch,threshold=threshold,images=n,misleading_images=int(pos.sum()),prediction_sha256=sha(p),**{'binary_'+k:v for k,v in b.items()})
        views={}
        for name,yt,yp,sc,old in [('conditional',truth[pos],cp[pos],scores[pos,1:],cref),('pipeline',truth,pipe,scores[:,1:]*bp[:,None],pref)]:
            g={}
            for avg in ['macro','micro','weighted']:
                pp,rr,ff,_=precision_recall_fscore_support(yt,yp,average=avg,zero_division=0); g.update({avg+'_precision':pp,avg+'_recall':rr,avg+'_f1':ff})
            g.update(exact_match_accuracy=accuracy_score(yt,yp),hamming_loss=hamming_loss(yt,yp)); verify(g,old)
            pp,rr,ff,support=precision_recall_fscore_support(yt,yp,average=None,zero_division=0); aps=[]; aucs=[]
            for j,c in enumerate(cats):
                ap=float(average_precision_score(yt[:,j],sc[:,j])) if support[j]>0 else None
                auc=float(roc_auc_score(yt[:,j],sc[:,j])) if 0<support[j]<len(yt) else None
                aps.append(ap); aucs.append(auc); per.append(dict(split=split,view=name,images=len(yt),category=c,support=int(support[j]),precision=pp[j],recall=rr[j],f1=ff[j],AP=ap,ROC_AUC=auc))
            for key,vals in [('AP',aps),('ROC_AUC',aucs)]:
                valid=[x for x in vals if x is not None]; g['macro_'+key]=float(np.mean(valid)) if valid else None; g[key+'_evaluable_categories']=len(valid)
            g['images']=len(yt); views[name]=g; row.update({name+'_'+k:v for k,v in g.items()})
        rank=np.argsort(-scores[:,1:],axis=1,kind='stable'); ranked=np.take_along_axis(truth,rank,axis=1); recovered=ranked[:,:2].sum(axis=1); two=pos&(truth.sum(axis=1)==2)
        for view,gate in [('conditional',np.ones(n,bool)),('pipeline',bp)]:
            for metric,values,eligible,mult in [('hit1',ranked[:,0],pos,1),('hit2_any_two_labels',recovered>0,two,1),('both_at2_two_labels',recovered==2,two,1),('recall_at2_two_labels',recovered,two,2)]:
                num=int((values*gate)[eligible].sum()); count=int(eligible.sum()); den=count*mult; rate=num/den if den else None
                rec=dict(split=split,view=view,metric=metric,numerator=num,eligible_images=count,denominator=den,rate=rate); ranks.append(rec)
                for k in ['numerator','eligible_images','denominator','rate']: row[view+'_'+metric+'_'+k]=rec[k]
        rows.append(row); summaries[split]=dict(binary=b,category_views=views,ranking=[x for x in ranks if x['split']==split],prediction_sha256=sha(p),selected_epoch=epoch,images=n,misleading_images=int(pos.sum()))
    team=pd.read_csv(io.BytesIO(read(r+'final_consolidation/team_model_comparison_row.csv'))); extra=rows[-1]
    existing = {k.casefold(): k for k in team.columns}
    assert len(existing) == len(team.columns), "Duplicate original team columns"
    for k,value in extra.items():
        if k.casefold() in existing:
            if k not in team.columns:
                np.testing.assert_allclose(team[existing[k.casefold()]].to_numpy(dtype=float), float(value), rtol=1e-7, atol=1e-8)
            continue
        team[k]=json.dumps(value) if isinstance(value,list) else value
        existing[k.casefold()] = k
    assert len({k.casefold() for k in team.columns}) == len(team.columns)
    pd.DataFrame(rows).to_csv(output/'evaluation_summary.csv',index=False); pd.DataFrame(per).to_csv(output/'per_category_metrics.csv',index=False); pd.DataFrame(ranks).to_csv(output/'ranking_metrics.csv',index=False); team.to_csv(output/'team_model_comparison_row_extended.csv',index=False)
    (output/'evaluation_summary.json').write_text(json.dumps(dict(protocol_sha256=sha(r+'frozen_evaluation_protocol.json'),checkpoint_sha256={k:m[k+'_checkpoint_sha256'] for k in ['stage1','stage2']},stage1_provenance='Original cache lacks image IDs and categories; order from original notebook and frozen shared labels, aggregate metrics checked; individual IDs not independently verifiable.',splits=summaries,per_category=per),indent=2,allow_nan=False))
    print(pd.DataFrame(ranks).to_string(index=False)); print(pd.DataFrame(rows)[['split','binary_macro_f1','binary_macro_precision','binary_macro_recall']].to_string(index=False))

if __name__=='__main__':
    import sys
    evaluate(sys.argv[1],sys.argv[2])
