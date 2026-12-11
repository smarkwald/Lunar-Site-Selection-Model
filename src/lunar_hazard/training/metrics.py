import numpy as np

class BinarySegmentationMetrics:
    """Unsafe (1) is positive. Undefined zero-denominator ratios are None."""
    def __init__(self, threshold=.5, ignore_index=255): self.threshold=threshold; self.ignore_index=ignore_index; self.reset()
    def reset(self): self.tp=self.fp=self.tn=self.fn=0
    def update(self, probabilities, targets):
        p=np.asarray(probabilities)>=self.threshold; t=np.asarray(targets); valid=t!=self.ignore_index; p=p[valid]; t=t[valid]==1
        self.tp+=int((p&t).sum()); self.fp+=int((p&~t).sum()); self.tn+=int((~p&~t).sum()); self.fn+=int((~p&t).sum())
    @staticmethod
    def _ratio(n,d): return n/d if d else None
    def compute(self):
        iou=self._ratio(self.tp,self.tp+self.fp+self.fn); precision=self._ratio(self.tp,self.tp+self.fp); recall=self._ratio(self.tp,self.tp+self.fn)
        f1=None if precision is None or recall is None or precision+recall==0 else 2*precision*recall/(precision+recall)
        return {"tp":self.tp,"fp":self.fp,"tn":self.tn,"fn":self.fn,"iou":iou,"precision":precision,"recall":recall,"f1":f1,"threshold":self.threshold}

class MulticlassSegmentationMetrics:
    def __init__(self,num_classes,ignore_index=255,class_names=None):
        self.num_classes=num_classes; self.ignore_index=ignore_index; self.class_names=class_names or [str(i) for i in range(num_classes)]; self.reset()
        if len(self.class_names)!=num_classes: raise ValueError("class_names must match num_classes")
    def reset(self): self.confusion=np.zeros((self.num_classes,self.num_classes),dtype=np.int64)
    def update(self,predictions,targets):
        p=np.asarray(predictions); t=np.asarray(targets)
        if p.ndim==t.ndim+1: p=p.argmax(axis=1)
        valid=t!=self.ignore_index; p=p[valid].astype(int); t=t[valid].astype(int)
        if np.any((p<0)|(p>=self.num_classes)|(t<0)|(t>=self.num_classes)): raise ValueError("Class index outside configured range")
        self.confusion+=np.bincount(self.num_classes*t+p,minlength=self.num_classes**2).reshape(self.num_classes,self.num_classes)
    @staticmethod
    def _ratio(n,d): return float(n/d) if d else None
    def compute(self):
        per_class={}; ious=[]; dices=[]
        for index,name in enumerate(self.class_names):
            tp=self.confusion[index,index]; fp=self.confusion[:,index].sum()-tp; fn=self.confusion[index,:].sum()-tp
            iou=self._ratio(tp,tp+fp+fn); dice=self._ratio(2*tp,2*tp+fp+fn); precision=self._ratio(tp,tp+fp); recall=self._ratio(tp,tp+fn)
            per_class[name]={"tp":int(tp),"fp":int(fp),"fn":int(fn),"iou":iou,"dice":dice,"precision":precision,"recall":recall}
            if iou is not None: ious.append(iou)
            if dice is not None: dices.append(dice)
        return {"confusion_matrix":self.confusion.tolist(),"per_class":per_class,"macro_iou":float(np.mean(ious)) if ious else None,"macro_dice":float(np.mean(dices)) if dices else None}
