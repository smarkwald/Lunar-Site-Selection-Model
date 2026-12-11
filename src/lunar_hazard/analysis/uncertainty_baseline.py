"""Incremental deterministic softmax uncertainty and calibration analysis."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.polar_annotations import parse_polar_image_acquisition_key
from ..training.metrics import MulticlassSegmentationMetrics
from ..uncertainty.inference import ProbabilityPredictor
from ..uncertainty.metrics import StreamingCalibration, expected_calibration_error


CLASS_NAMES=("ground","rock","shadow")


class BinaryStreamingCalibration:
    def __init__(self,n_bins=15): self.n_bins=n_bins; self.counts=np.zeros(n_bins,np.int64); self.probability=np.zeros(n_bins); self.positive=np.zeros(n_bins)
    def update(self,probability,outcome):
        probability=np.asarray(probability); outcome=np.asarray(outcome); bins=np.minimum((probability*self.n_bins).astype(int),self.n_bins-1); np.add.at(self.counts,bins,1); np.add.at(self.probability,bins,probability); np.add.at(self.positive,bins,outcome)
    def compute(self):
        edges=np.linspace(0,1,self.n_bins+1); bins=[]
        for index,count in enumerate(self.counts): bins.append({"lower":float(edges[index]),"upper":float(edges[index+1]),"count":int(count),"mean_probability":float(self.probability[index]/count) if count else None,"positive_fraction":float(self.positive[index]/count) if count else None})
        calibration=[{"count":item["count"],"mean_confidence":item["mean_probability"],"accuracy":item["positive_fraction"]} for item in bins]
        return {"count":int(self.counts.sum()),"ece":expected_calibration_error(calibration),"bins":bins,"definition":"One-versus-rest calibration of class probability against binary class membership."}


class DistributionAccumulator:
    def __init__(self,bins=4096): self.bins=bins; self.count=0; self.conf_sum=0.; self.entropy_sum=0.; self.conf_hist=np.zeros(bins,np.int64); self.entropy_hist=np.zeros(bins,np.int64); self.thresholds={str(v):0 for v in (.7,.8,.9,.95)}
    def update(self,confidence,entropy):
        confidence=np.asarray(confidence); entropy=np.asarray(entropy); self.count+=len(confidence); self.conf_sum+=float(confidence.sum()); self.entropy_sum+=float(entropy.sum()); np.add.at(self.conf_hist,np.minimum((confidence*self.bins).astype(int),self.bins-1),1); np.add.at(self.entropy_hist,np.minimum((entropy*self.bins).astype(int),self.bins-1),1)
        for threshold in self.thresholds: self.thresholds[threshold]+=int((confidence>=float(threshold)).sum())
    def _median(self,hist):
        if not self.count: return None
        index=int(np.searchsorted(np.cumsum(hist),(self.count+1)//2)); return (index+.5)/self.bins
    def compute(self):
        return {"count":self.count,"mean_confidence":self.conf_sum/self.count if self.count else None,"median_confidence_histogram_estimate":self._median(self.conf_hist),
                "mean_entropy":self.entropy_sum/self.count if self.count else None,"median_entropy_histogram_estimate":self._median(self.entropy_hist),
                "high_confidence_fractions":{threshold:count/self.count if self.count else None for threshold,count in self.thresholds.items()},
                "histogram_bins":self.bins,"confidence_histogram":self.conf_hist.tolist(),"entropy_histogram":self.entropy_hist.tolist()}


def _neighbor(mask):
    result=np.zeros(mask.shape,bool); result[1:]|=mask[:-1]; result[:-1]|=mask[1:]; result[:,1:]|=mask[:,:-1]; result[:,:-1]|=mask[:,1:]; return result


def _paths(cfg,row):
    data=cfg["data"]; root=Path(data["root"]); image_dir=Path(data.get("image_dir","images")); mask_dir=Path(data.get("mask_dir","masks")); return ((image_dir if image_dir.is_absolute() else root/image_dir)/row["image"],(mask_dir if mask_dir.is_absolute() else root/mask_dir)/row["mask"])


def _validation_rows(cfg):
    data=cfg["data"]; root=Path(data["root"])
    with (root/data.get("manifest","manifest.csv")).open(newline="",encoding="utf-8") as stream: rows=[row for row in csv.DictReader(stream) if row.get("split")=="val"]
    limit=data.get("max_val_samples"); return rows[:int(limit)] if limit else rows


def run_uncertainty_baseline(cfg,checkpoint,output_dir,*,expected_validation_count=35,n_bins=15):
    output=Path(output_dir); artifacts=output/"probability_artifacts"; artifacts.mkdir(parents=True,exist_ok=True); rows=_validation_rows(cfg)
    if len(rows)!=expected_validation_count: raise ValueError(f"Expected {expected_validation_count} validation images, found {len(rows)}")
    predictor=ProbabilityPredictor(cfg,checkpoint); overall=StreamingCalibration(3,n_bins); conditioned={name:StreamingCalibration(3,n_bins) for name in CLASS_NAMES}; ovr={name:BinaryStreamingCalibration(n_bins) for name in CLASS_NAMES}; sides=defaultdict(lambda:StreamingCalibration(3,n_bins)); groups=defaultdict(lambda:StreamingCalibration(3,n_bins)); class_risk={name:StreamingCalibration(3,n_bins) for name in ("rock","shadow")}
    segmentation = MulticlassSegmentationMetrics(3, 255, list(CLASS_NAMES))
    distributions={"correct":DistributionAccumulator(),"rock_false_negative":DistributionAccumulator(),"shadow_false_negative":DistributionAccumulator()}; spatial=defaultdict(lambda:{"entropy_sum":0.,"confidence_sum":0.,"count":0}); per_image=[]
    for row in rows:
        image_path,mask_path=_paths(cfg,row)
        with Image.open(image_path) as opened: image=opened.copy()
        with Image.open(mask_path) as opened: target=np.asarray(opened.convert("L"))
        probabilities,coverage,box=predictor.predict(image,{"image":row["image"]}); valid=(target!=cfg["data"].get("ignore_index",255))&coverage; flat_prob=probabilities[:,valid].T.astype(np.float64); flat_target=target[valid].astype(int)
        if not np.allclose(flat_prob.sum(1),1,atol=1e-5): raise RuntimeError(f"Probability normalization failed for {row['id']}")
        prediction=np.zeros(target.shape,np.uint8); prediction[coverage]=probabilities[:,coverage].argmax(0); confidence=np.full(target.shape,np.nan,np.float32); entropy=np.full(target.shape,np.nan,np.float32); margin=np.full(target.shape,np.nan,np.float32)
        confidence[valid]=flat_prob.max(1); uncertainty=1-confidence; clipped=np.clip(flat_prob,1e-12,1); entropy[valid]=-(clipped*np.log(clipped)).sum(1)/np.log(3); ordered=np.sort(flat_prob,axis=1); margin[valid]=ordered[:,-1]-ordered[:,-2]; error=prediction[valid]!=flat_target
        segmentation.update(prediction[valid], flat_target)
        overall.update(flat_prob,flat_target,entropy[valid])
        parsed=parse_polar_image_acquisition_key(image_path); side="unknown" if not parsed else parsed["key"][4]; sides[side].update(flat_prob,flat_target,entropy[valid]); groups[row.get("acquisition_group","unknown")].update(flat_prob,flat_target,entropy[valid])
        for index,name in enumerate(CLASS_NAMES):
            selected=flat_target==index; conditioned[name].update(flat_prob[selected],flat_target[selected],entropy[valid][selected]); ovr[name].update(flat_prob[:,index],selected)
            if name in class_risk: class_risk[name].update(flat_prob[selected],flat_target[selected],entropy[valid][selected])
        distributions["correct"].update(confidence[valid][~error],entropy[valid][~error])
        for index,name in ((1,"rock_false_negative"),(2,"shadow_false_negative")):
            selected=(target==index)&valid&(prediction!=index); distributions[name].update(confidence[selected],entropy[selected])
        boundary_rock=valid&((_neighbor(target==1)&(target!=1))|((target==1)&_neighbor(target!=1))); boundary_shadow=valid&((_neighbor(target==2)&(target!=2))|((target==2)&_neighbor(target!=2))); intensity=np.asarray(image,dtype=np.float32); low=valid&(intensity<=np.quantile(intensity[valid],.25))
        for name,selected in {"rock_boundary":boundary_rock,"shadow_boundary":boundary_shadow,"ground_rock_interface":valid&((_neighbor(target==0)&(target==1))|(_neighbor(target==1)&(target==0))),"ground_shadow_interface":valid&((_neighbor(target==0)&(target==2))|(_neighbor(target==2)&(target==0))),"low_illumination_quartile":low,"incorrect":valid&(prediction!=target),"correct":valid&(prediction==target)}.items():
            spatial[name]["entropy_sum"]+=float(np.nansum(entropy[selected])); spatial[name]["confidence_sum"]+=float(np.nansum(confidence[selected])); spatial[name]["count"]+=int(selected.sum())
        rock_fn=(target==1)&valid&(prediction!=1); shadow_fn=(target==2)&valid&(prediction!=2)
        per_image.append({"sample_id":row["id"],"image":str(image_path),"camera_side":side,"acquisition_group":row.get("acquisition_group"),"valid_pixels":int(valid.sum()),"errors":int(error.sum()),
                          "mean_entropy":float(np.nanmean(entropy[valid])),"mean_confidence":float(np.nanmean(confidence[valid])),"mean_confidence_uncertainty":float(np.nanmean(uncertainty[valid])),"mean_probability_margin":float(np.nanmean(margin[valid])),"rock_false_negatives":int(rock_fn.sum()),"shadow_false_negatives":int(shadow_fn.sum()),
                          "high_confidence_rock_false_negatives":int((rock_fn&(confidence>=.9)).sum()),"high_confidence_shadow_false_negatives":int((shadow_fn&(confidence>=.9)).sum()),"roi_pixel_box":list(box)})
        np.savez_compressed(artifacts/f"{row['id']}.npz",probabilities=probabilities.astype(np.float16),prediction=prediction,target=target,coverage=coverage,confidence=confidence.astype(np.float16),uncertainty=uncertainty.astype(np.float16),entropy=entropy.astype(np.float16),margin=margin.astype(np.float16))
    report={"definition":"Single deterministic model softmax confidence, normalized predictive entropy, 1-confidence, and top-two probability margin; not epistemic uncertainty.","checkpoint":str(Path(checkpoint).resolve()),"checkpoint_epoch":predictor.checkpoint_epoch,"validation_sample_ids":[row["id"] for row in rows],
            "segmentation":segmentation.compute(),"overall":overall.compute(),"ground_truth_conditioned_multiclass_calibration":{name:value.compute() for name,value in conditioned.items()},
            "one_vs_rest_class_probability_calibration":{name:value.compute() for name,value in ovr.items()},"camera_side":{name:value.compute() for name,value in sides.items()},"acquisition_group":{name:value.compute() for name,value in groups.items()},
            "class_specific_error_detection":{name:value.compute() for name,value in class_risk.items()},"false_negative_and_correct_distributions":{name:value.compute() for name,value in distributions.items()},
            "spatial_summary":{name:{"count":value["count"],"mean_entropy":value["entropy_sum"]/value["count"] if value["count"] else None,"mean_confidence":value["confidence_sum"]/value["count"] if value["count"] else None} for name,value in spatial.items()},"per_image":per_image,
            "limitations":["Pixels and images within three acquisition groups are not statistically independent.","Uncertainty proxies are deterministic softmax summaries, not epistemic uncertainty or landing-safety probabilities."]}
    path=output/"uncertainty_calibration_report.json"; path.write_text(json.dumps(report,indent=2),encoding="utf-8"); return path,report
