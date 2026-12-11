"""Publication figures for deterministic softmax uncertainty analysis."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .visualization import CLASS_COLORS


def _save(fig,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); fig.subplots_adjust(wspace=.28,hspace=.28); fig.savefig(path.with_suffix(".png"),dpi=300,bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight"); plt.close(fig)


def _artifact(output,sample):
    with np.load(Path(output)/"probability_artifacts"/f"{sample}.npz") as loaded: return {key:loaded[key] for key in loaded.files}


def _image(row):
    with Image.open(row["image"]) as opened: return np.asarray(opened)


def plot_semantic_example(row,artifact,path):
    valid=artifact["target"]!=255; fig,axes=plt.subplots(1,3,figsize=(11,3.5)); axes[0].imshow(_image(row),cmap="gray"); axes[0].set_title("Original")
    for ax,array,title in ((axes[1],artifact["target"],"Ground truth"),(axes[2],artifact["prediction"],"Prediction")):
        ax.set_facecolor("#333333"); ax.imshow(np.ma.masked_where(~valid,array),cmap=CLASS_COLORS,vmin=0,vmax=2); ax.set_title(title)
    for ax in axes: ax.axis("off")
    _save(fig,path)


def plot_uncertainty_map(row,artifact,key,path,title,cmap):
    valid=artifact["target"]!=255; fig,axes=plt.subplots(1,2,figsize=(9,4)); axes[0].imshow(_image(row),cmap="gray"); axes[0].set_title(row["sample_id"]); axes[0].axis("off")
    image=axes[1].imshow(np.ma.masked_where(~valid,artifact[key]),cmap=cmap,vmin=0,vmax=1); axes[1].set_title(title); axes[1].axis("off"); fig.colorbar(image,ax=axes[1],fraction=.046); _save(fig,path)


def plot_distributions(report,path):
    values=report["false_negative_and_correct_distributions"]; bins=np.linspace(0,1,len(values["correct"]["entropy_histogram"]),endpoint=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,color in (("correct","#2CA02C"),("rock_false_negative","#D62728"),("shadow_false_negative","#665191")):
        item=values[name]; conf=np.asarray(item["confidence_histogram"],float); ent=np.asarray(item["entropy_histogram"],float); axes[0].plot(bins,conf/conf.sum() if conf.sum() else conf,label=name.replace("_"," "),color=color); axes[1].plot(bins,ent/ent.sum() if ent.sum() else ent,label=name.replace("_"," "),color=color)
    axes[0].set_xlabel("Maximum softmax confidence"); axes[1].set_xlabel("Normalized predictive entropy");
    for ax in axes: ax.set_ylabel("Fraction of category pixels per bin"); ax.grid(alpha=.2)
    axes[0].legend(); _save(fig,path)


def _reliability(ax,data,label,color):
    bins=data["reliability_bins"]; x=[item["mean_confidence"] for item in bins if item["count"]]; y=[item["accuracy"] for item in bins if item["count"]]; sizes=[max(12,np.sqrt(item["count"])) for item in bins if item["count"]]; ax.scatter(x,y,s=sizes,label=label,color=color,alpha=.8)


def plot_reliability(report,path):
    fig,ax=plt.subplots(figsize=(5.5,5)); _reliability(ax,report["overall"],"All valid pixels","#4C78A8"); ax.plot([0,1],[0,1],"k--",label="Perfect calibration"); ax.set(xlabel="Mean confidence",ylabel="Accuracy",xlim=(0,1),ylim=(0,1)); ax.grid(alpha=.2); ax.legend(); ax.set_title(f"Reliability (ECE={report['overall']['ece']:.4f})"); _save(fig,path)


def plot_risk_coverage(report,path):
    values=report["overall"]["risk_coverage"]; coverage=np.asarray(values["coverage"]); risk=np.asarray(values["risk"]); selected=coverage>0
    fig,ax=plt.subplots(figsize=(6,4)); ax.plot(coverage[selected],risk[selected],color="#D62728"); ax.set(xlabel="Coverage retained (lowest entropy first)",ylabel="Risk (error fraction)",xlim=(0,1),ylim=(0,max(.01,float(risk.max())*1.05))); ax.grid(alpha=.2); _save(fig,path)


def plot_false_negative(row,artifact,class_index,path,title):
    valid=artifact["target"]!=255; selected=valid&(artifact["target"]==class_index)&(artifact["prediction"]!=class_index)&(artifact["confidence"]>=.9); fig,axes=plt.subplots(1,3,figsize=(12,4)); image=_image(row); axes[0].imshow(image,cmap="gray"); axes[0].set_title("Original")
    axes[1].imshow(image,cmap="gray"); axes[1].imshow(np.ma.masked_where(~selected,selected),cmap="Reds",alpha=.75,vmin=0,vmax=1); axes[1].set_title("High-confidence false negatives")
    entropy=axes[2].imshow(np.ma.masked_where(~valid,artifact["entropy"]),cmap="magma",vmin=0,vmax=1); axes[2].set_title("Normalized entropy"); fig.colorbar(entropy,ax=axes[2],fraction=.046)
    for ax in axes: ax.axis("off")
    fig.suptitle(title); _save(fig,path)


def plot_camera_reliability(report,path):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharex=True,sharey=True)
    for ax,side,color in zip(axes,("L","R"),("#4C78A8","#F58518")):
        if side in report["camera_side"]:
            _reliability(ax,report["camera_side"][side],f"{side} camera",color)
            ax.legend()
        ax.plot([0,1],[0,1],"k--"); ax.set(xlabel="Mean confidence",ylabel="Accuracy",xlim=(0,1),ylim=(0,1)); ax.grid(alpha=.2)
    _save(fig,path)


def generate_uncertainty_figures(report,output_dir):
    output=Path(output_dir); figures=output/"figures"; rows=report["per_image"]; representative=max(rows,key=lambda row:row["errors"]); rock=max(rows,key=lambda row:row["high_confidence_rock_false_negatives"]); shadow=max(rows,key=lambda row:row["high_confidence_shadow_false_negatives"])
    artifact=_artifact(output,representative["sample_id"]); plot_semantic_example(representative,artifact,figures/"01_semantic_prediction"); plot_uncertainty_map(representative,artifact,"confidence",figures/"02_confidence_map","Maximum softmax confidence","viridis"); plot_uncertainty_map(representative,artifact,"entropy",figures/"03_predictive_entropy","Normalized predictive entropy","magma")
    plot_distributions(report,figures/"04_uncertainty_distributions"); plot_reliability(report,figures/"05_reliability_diagram"); plot_risk_coverage(report,figures/"06_risk_coverage")
    plot_false_negative(rock,_artifact(output,rock["sample_id"]),1,figures/"07_high_confidence_rock_false_negatives",f"Rock false negatives: {rock['sample_id']}"); plot_false_negative(shadow,_artifact(output,shadow["sample_id"]),2,figures/"08_high_confidence_shadow_false_negatives",f"Shadow false negatives: {shadow['sample_id']}"); plot_camera_reliability(report,figures/"09_camera_side_reliability")
    manifest={"semantic_and_maps":{"sample_id":representative["sample_id"],"reason":"largest total pixel error count"},"rock_false_negatives":{"sample_id":rock["sample_id"],"reason":"largest count of confidence>=0.9 rock false negatives"},"shadow_false_negatives":{"sample_id":shadow["sample_id"],"reason":"largest count of confidence>=0.9 shadow false negatives"}}
    (output/"figure_selection_manifest.json").write_text(__import__("json").dumps(manifest,indent=2),encoding="utf-8")
