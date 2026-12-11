import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch

from lunar_hazard.analysis.uncertainty_baseline import run_uncertainty_baseline
from lunar_hazard.analysis.uncertainty_visualization import generate_uncertainty_figures
from lunar_hazard.models import UNet
from lunar_hazard.uncertainty.inference import infer_single_image
from lunar_hazard.uncertainty.metrics import (StreamingCalibration, calibration_metrics, expected_calibration_error,
                                              probability_uncertainty, reliability_bins, risk_coverage_metrics)
from lunar_hazard.utils.checkpointing import save_checkpoint


def test_probability_uncertainty_normalization_entropy_confidence_margin():
    probabilities=np.array([[.8,.2],[.1,.5],[.1,.3]])
    values=probability_uncertainty(probabilities,axis=0)
    assert values["confidence"]==pytest.approx([.8,.5])
    assert values["uncertainty"]==pytest.approx([.2,.5]) and values["margin"]==pytest.approx([.7,.2])
    assert np.all((values["entropy"]>=0)&(values["entropy"]<=1))
    with pytest.raises(ValueError,match="sum to one"): probability_uncertainty(probabilities*.5,axis=0)


def test_nll_brier_ece_and_reliability_empty_bins():
    probabilities=np.array([[.8,.1,.1],[.2,.7,.1],[.1,.2,.7]]); targets=np.array([0,1,2]); result=calibration_metrics(probabilities,targets,n_bins=5)
    assert result["negative_log_likelihood"]==pytest.approx(-np.log([.8,.7,.7]).mean())
    expected=np.square(probabilities-np.eye(3)).sum(1).mean(); assert result["brier_score"]==pytest.approx(expected)
    assert len(result["reliability_bins"])==5 and any(item["count"]==0 and item["accuracy"] is None for item in result["reliability_bins"])
    bins=reliability_bins([.9,.6],[1,0],2); assert expected_calibration_error(bins)==pytest.approx(.25)


def test_risk_coverage_and_error_detection_rank_uncertain_errors():
    result=risk_coverage_metrics([.1,.2,.8,.9],[0,0,1,1],points=5)
    assert result["risk"][1]==0 and result["risk"][-1]==.5
    assert result["error_detection_auroc"]==pytest.approx(1) and result["error_detection_auprc"]==pytest.approx(1)


def test_streaming_calibration_tracks_counts_and_bins():
    probabilities=np.array([[.8,.1,.1],[.2,.7,.1],[.1,.2,.7]]); targets=np.array([0,1,0]); entropy=probability_uncertainty(probabilities.T)["entropy"]
    stream=StreamingCalibration(3,n_bins=5,risk_bins=20); stream.update(probabilities[:2],targets[:2],entropy[:2]); stream.update(probabilities[2:],targets[2:],entropy[2:]); result=stream.compute()
    assert result["count"]==3 and sum(item["count"] for item in result["reliability_bins"])==3
    assert result["negative_log_likelihood"]==pytest.approx(calibration_metrics(probabilities,targets,5)["negative_log_likelihood"])


def _fixture(tmp_path):
    images=tmp_path/"images"/"Terrain01"/"PosA_1500_Loff"/"Sun_180"; masks=tmp_path/"masks"; images.mkdir(parents=True); masks.mkdir(); rows=[]
    for index,side in enumerate(("L","R")):
        rel=f"Terrain01/PosA_1500_Loff/Sun_180/Cam{side}_{index}_1024.png"; Image.fromarray(np.tile(np.arange(12,dtype=np.uint8),(10,1))).save(tmp_path/"images"/rel)
        mask=np.full((10,12),255,np.uint8); mask[3:,1:11]=0; mask[5:7,3:5]=1; mask[7:9,7:9]=2; Image.fromarray(mask).save(masks/f"{side}.png")
        rows.append({"id":side,"image":rel,"mask":f"{side}.png","split":"val","acquisition_group":f"g{side}"})
    with (tmp_path/"manifest.csv").open("w",newline="") as stream: writer=csv.DictWriter(stream,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    cfg={"seed":1,"device":"cpu","preprocessing":{"roi":{"mode":"none"}},"data":{"root":str(tmp_path),"image_dir":"images","mask_dir":"masks","manifest":"manifest.csv","resize":[8,8],"image_scale":255.,"mean":[0.],"std":[1.],"ignore_index":255,"allowed_labels":[0,1,2],"class_names":["ground","rock","shadow"],"evaluation_split":"val","num_workers":0},"model":{"in_channels":1,"out_channels":3,"base_channels":8,"depth":1},"training":{"batch_size":1,"epochs":1,"learning_rate":.001,"weight_decay":0,"loss":"multiclass_combined","dice_weight":.5,"class_weights":[1.,2.,2.],"mixed_precision":False,"resume":None,"scheduler":None},"outputs":{"checkpoint":"unused","metrics":"unused","history":"unused","figures":"unused"}}
    torch.manual_seed(2); model=UNet(**cfg["model"]); optimizer=torch.optim.Adam(model.parameters()); checkpoint=tmp_path/"model.pt"; save_checkpoint(checkpoint,model,optimizer,0,0,cfg); return cfg,checkpoint,rows


def test_incremental_uncertainty_excludes_ignore_and_preserves_shapes(tmp_path):
    cfg,checkpoint,rows=_fixture(tmp_path); _,report=run_uncertainty_baseline(cfg,checkpoint,tmp_path/"analysis",expected_validation_count=2,n_bins=5)
    assert report["overall"]["count"]==2*7*10 and set(report["camera_side"])=={"L","R"}
    with np.load(tmp_path/"analysis/probability_artifacts/L.npz") as artifact:
        assert artifact["probabilities"].shape==(3,10,12) and artifact["prediction"].shape==(10,12)
        valid=artifact["target"]!=255; assert np.allclose(artifact["probabilities"][:,valid].sum(0),1,atol=2e-3)
    assert report["ground_truth_conditioned_multiclass_calibration"]["rock"]["count"]==8


def test_single_image_outputs_original_shapes_and_figures(tmp_path):
    cfg,checkpoint,rows=_fixture(tmp_path); image=tmp_path/"images"/rows[0]["image"]; (tmp_path/"masks").rename(tmp_path/"masks_unavailable"); result=infer_single_image(cfg,checkpoint,image,tmp_path/"single")
    assert result["original_size"]==[12,10]
    probabilities=np.load(tmp_path/"single/class_probabilities.npy"); assert probabilities.shape==(3,10,12)
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(0),1,atol=1e-5)
    confidence=np.load(tmp_path/"single/confidence.npy"); entropy=np.load(tmp_path/"single/entropy.npy")
    assert np.nanmin(confidence)>=0 and np.nanmax(confidence)<=1 and np.nanmin(entropy)>=0 and np.nanmax(entropy)<=1
    assert Image.open(tmp_path/"single/predicted_segmentation.png").size==(12,10)
    assert (tmp_path/"single/uncertainty_composite.png").exists() and (tmp_path/"single/inference_metadata.json").exists()
    metadata=json.loads((tmp_path/"single/inference_metadata.json").read_text()); manifest=json.loads((tmp_path/"single/output_manifest.json").read_text())
    assert metadata["ground_truth_used"] is False and metadata["map_shape"]==[10,12] and metadata["probability_sum_max_abs_error"]<1e-5
    assert metadata["inference_runtime_seconds"]>=0 and manifest["ground_truth_inputs"]==[] and all((tmp_path/"single"/item["name"]).exists() for item in manifest["files"])


def test_single_image_rejects_incompatible_checkpoint_config(tmp_path):
    cfg,checkpoint,rows=_fixture(tmp_path); cfg["preprocessing"]={"roi":{"mode":"fixed_roi","x_min":0.,"y_min":.5,"x_max":1.,"y_max":1.}}
    with pytest.raises(ValueError,match="preprocessing"):
        infer_single_image(cfg,checkpoint,tmp_path/"images"/rows[0]["image"],tmp_path/"incompatible")


def test_uncertainty_figure_generation(tmp_path):
    cfg,checkpoint,_=_fixture(tmp_path); _,report=run_uncertainty_baseline(cfg,checkpoint,tmp_path/"analysis",expected_validation_count=2,n_bins=5); generate_uncertainty_figures(report,tmp_path/"analysis")
    assert len(list((tmp_path/"analysis/figures").glob("*.png")))==9 and len(list((tmp_path/"analysis/figures").glob("*.pdf")))==9
    assert json.loads((tmp_path/"analysis/figure_selection_manifest.json").read_text())
