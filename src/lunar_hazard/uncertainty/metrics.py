"""Deterministic softmax uncertainty and calibration metrics."""
import numpy as np

_trapezoid=np.trapezoid if hasattr(np,"trapezoid") else np.trapz


def probability_uncertainty(probabilities,axis=0):
    probabilities=np.asarray(probabilities,dtype=np.float64)
    if probabilities.shape[axis]<2: raise ValueError("At least two classes are required")
    sums=probabilities.sum(axis=axis)
    if not np.allclose(sums,1,atol=1e-5): raise ValueError("Class probabilities do not sum to one")
    confidence=probabilities.max(axis=axis); clipped=np.clip(probabilities,1e-12,1); entropy=-(clipped*np.log(clipped)).sum(axis=axis)/np.log(probabilities.shape[axis])
    sorted_probabilities=np.sort(probabilities,axis=axis); margin=np.take(sorted_probabilities,-1,axis=axis)-np.take(sorted_probabilities,-2,axis=axis)
    return {"confidence":confidence,"uncertainty":1-confidence,"entropy":entropy,"margin":margin}


def reliability_bins(confidence,correct,n_bins=15):
    confidence=np.asarray(confidence,dtype=np.float64).ravel(); correct=np.asarray(correct,dtype=np.float64).ravel()
    if confidence.shape!=correct.shape: raise ValueError("confidence and correctness shapes differ")
    edges=np.linspace(0,1,n_bins+1); indices=np.minimum(np.searchsorted(edges,confidence,side="right")-1,n_bins-1); indices=np.maximum(indices,0); bins=[]
    for index in range(n_bins):
        selected=indices==index; count=int(selected.sum())
        bins.append({"lower":float(edges[index]),"upper":float(edges[index+1]),"count":count,
                     "mean_confidence":float(confidence[selected].mean()) if count else None,"accuracy":float(correct[selected].mean()) if count else None})
    return bins


def expected_calibration_error(bins):
    total=sum(item["count"] for item in bins)
    return None if not total else float(sum(item["count"]*abs(item["accuracy"]-item["mean_confidence"]) for item in bins if item["count"])/total)


def calibration_metrics(probabilities,targets,n_bins=15):
    probabilities=np.asarray(probabilities,dtype=np.float64); targets=np.asarray(targets,dtype=np.int64).ravel()
    if probabilities.ndim!=2 or probabilities.shape[1]<2 or len(probabilities)!=len(targets): raise ValueError("Expected probabilities [N,C] and targets [N]")
    if np.any((targets<0)|(targets>=probabilities.shape[1])): raise ValueError("Target class outside probability range")
    if not np.allclose(probabilities.sum(1),1,atol=1e-5): raise ValueError("Class probabilities do not sum to one")
    rows=np.arange(len(targets)); true=np.clip(probabilities[rows,targets],1e-12,1); one_hot=np.eye(probabilities.shape[1])[targets]; confidence=probabilities.max(1); prediction=probabilities.argmax(1); bins=reliability_bins(confidence,prediction==targets,n_bins)
    return {"count":len(targets),"negative_log_likelihood":float(-np.log(true).mean()),"brier_score":float(np.square(probabilities-one_hot).sum(1).mean()),
            "ece":expected_calibration_error(bins),"reliability_bins":bins,"accuracy":float((prediction==targets).mean())}


def binary_calibration_metrics(probability,outcome,n_bins=15):
    probability=np.asarray(probability,dtype=np.float64).ravel(); outcome=np.asarray(outcome,dtype=bool).ravel(); bins=reliability_bins(probability,outcome,n_bins)
    return {"count":len(outcome),"ece":expected_calibration_error(bins),"brier_score":float(np.square(probability-outcome).mean()),"reliability_bins":bins}


def risk_coverage_metrics(uncertainty,errors,points=101):
    """Exact pixel risk-coverage and error-detection ranking metrics for small arrays."""
    uncertainty=np.asarray(uncertainty,dtype=np.float64).ravel(); errors=np.asarray(errors,dtype=bool).ravel()
    if uncertainty.shape!=errors.shape or not len(errors): raise ValueError("uncertainty/errors must be non-empty and aligned")
    order=np.argsort(uncertainty,kind="stable"); sorted_errors=errors[order]; cumulative=np.cumsum(sorted_errors); counts=np.arange(1,len(errors)+1); coverages=np.linspace(0,1,points); accepted=np.maximum(1,np.ceil(coverages*len(errors)).astype(int)); accepted[0]=1
    risks=cumulative[accepted-1]/accepted
    # Error detection treats larger uncertainty as a positive error score.
    descending=np.argsort(-uncertainty,kind="stable"); labels=errors[descending].astype(int); tp=np.cumsum(labels); fp=np.cumsum(1-labels); positives=labels.sum(); negatives=len(labels)-positives
    tpr=np.r_[0,tp/positives if positives else np.zeros_like(tp),1]; fpr=np.r_[0,fp/negatives if negatives else np.zeros_like(fp),1]; auroc=float(_trapezoid(tpr,fpr)) if positives and negatives else None
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0); recall=tp/positives if positives else np.zeros_like(tp,dtype=float); auprc=float(np.sum((recall-np.r_[0,recall[:-1]])*precision)) if positives else None
    return {"coverage":coverages.tolist(),"risk":risks.tolist(),"error_detection_auroc":auroc,"error_detection_auprc":auprc}


class StreamingCalibration:
    def __init__(self,num_classes=3,n_bins=15,risk_bins=1000):
        self.num_classes=num_classes; self.n_bins=n_bins; self.risk_bins=risk_bins; self.count=0; self.nll=0.; self.brier=0.; self.bin_count=np.zeros(n_bins,np.int64); self.bin_conf=np.zeros(n_bins); self.bin_correct=np.zeros(n_bins); self.error_hist=np.zeros(risk_bins,np.int64); self.correct_hist=np.zeros(risk_bins,np.int64)
    def update(self,probabilities,targets,uncertainty):
        probabilities=np.asarray(probabilities,dtype=np.float64); targets=np.asarray(targets,dtype=np.int64); uncertainty=np.asarray(uncertainty,dtype=np.float64); n=len(targets)
        if not n: return
        prediction=probabilities.argmax(1); confidence=probabilities.max(1); correct=prediction==targets; rows=np.arange(n); self.count+=n; self.nll+=float(-np.log(np.clip(probabilities[rows,targets],1e-12,1)).sum()); self.brier+=float(np.square(probabilities-np.eye(self.num_classes)[targets]).sum())
        bins=np.minimum((confidence*self.n_bins).astype(int),self.n_bins-1); np.add.at(self.bin_count,bins,1); np.add.at(self.bin_conf,bins,confidence); np.add.at(self.bin_correct,bins,correct)
        risk=np.minimum((np.clip(uncertainty,0,1)*self.risk_bins).astype(int),self.risk_bins-1); np.add.at(self.error_hist,risk,~correct); np.add.at(self.correct_hist,risk,correct)
    def compute(self):
        edges=np.linspace(0,1,self.n_bins+1); bins=[]
        for index in range(self.n_bins):
            count=int(self.bin_count[index]); bins.append({"lower":float(edges[index]),"upper":float(edges[index+1]),"count":count,"mean_confidence":float(self.bin_conf[index]/count) if count else None,"accuracy":float(self.bin_correct[index]/count) if count else None})
        error=self.error_hist; correct=self.correct_hist; accepted_error=np.cumsum(error); accepted_total=np.cumsum(error+correct); coverage=accepted_total/self.count if self.count else accepted_total.astype(float); risk=np.divide(accepted_error,accepted_total,out=np.zeros_like(accepted_error,dtype=float),where=accepted_total>0)
        # Descending uncertainty for error detection.
        tp=np.cumsum(error[::-1]); fp=np.cumsum(correct[::-1]); positives=error.sum(); negatives=correct.sum(); tpr=np.r_[0,tp/positives if positives else np.zeros_like(tp),1]; fpr=np.r_[0,fp/negatives if negatives else np.zeros_like(fp),1]
        precision=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0); recall=tp/positives if positives else np.zeros_like(tp,dtype=float)
        risk_points={}
        for target in (.5,.8,.9,.95,1.0):
            available=np.flatnonzero(coverage>=target); index=int(available[0]) if len(available) else len(coverage)-1; risk_points[str(target)]={"achieved_coverage":float(coverage[index]),"risk":float(risk[index])}
        return {"count":self.count,"negative_log_likelihood":self.nll/self.count if self.count else None,"brier_score":self.brier/self.count if self.count else None,"ece":expected_calibration_error(bins),"reliability_bins":bins,
                "risk_coverage":{"coverage":coverage.tolist(),"risk":risk.tolist(),"risk_at_requested_coverage":risk_points},"error_detection_auroc":float(_trapezoid(tpr,fpr)) if positives and negatives else None,
                "error_detection_auprc":float(np.sum((recall-np.r_[0,recall[:-1]])*precision)) if positives else None}
