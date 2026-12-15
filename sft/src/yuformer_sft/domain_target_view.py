"""Private evaluation view: frozen packed contexts, per-source target subsets only.

No tokenizer, corpus, file I/O or parameter update. Root supplies a checked
pack-ordinal source mapping derived from the pilot's private provenance files.
This view is for evaluation, never a released training manifest.
"""
class DomainTargetView:
    def __init__(self, dataset, pack_sources, source):
        if not isinstance(source, str) or not source:
            raise ValueError("domain source must be explicit")
        if len(pack_sources) != len(dataset):
            raise ValueError("pack provenance count differs from frozen dataset")
        if any(not isinstance(row, list) or any(not isinstance(x,str) or not x for x in row)
               for row in pack_sources):
            raise ValueError("pack provenance must list source for every real conversation")
        self.dataset, self.pack_sources, self.source = dataset, pack_sources, source
        self.manifest, self.identity = dataset.manifest, dataset.identity
    def __len__(self):
        return len(self.dataset)
    def item(self,index):
        values, labels = self.dataset.item(index)
        import torch
        segments = values["segment_ids"]
        if segments.shape != labels.shape:
            raise ValueError("shifted target and input segment geometry differs")
        sources = self.pack_sources[index]
        if bool(((labels != -100) & (segments >= len(sources))).any()):
            raise ValueError("positive target in segment without source provenance")
        keep = torch.zeros_like(labels, dtype=torch.bool)
        for ordinal, source in enumerate(sources):
            if source == self.source:
                keep |= segments == ordinal
        # Copy only labels. Never mutate memmaps, input IDs, segment/position
        # IDs, dataset arrays or labels owned by another view.
        labels = labels.clone()
        labels.masked_fill_(~keep, -100)
        return values, labels


def build_pack_sources(roster_rows, pack_rows, num_packs, allowed_sources):
    """Pure provenance join; reject incomplete, repeated or cross-split IDs."""
    selected={}
    for row in roster_rows:
        if row.get("split")!="validation":
            continue
        sid,source=row.get("sample_id"),row.get("source_id")
        if not isinstance(sid,str) or not sid or source not in allowed_sources or sid in selected:
            raise ValueError("invalid or duplicate validation record provenance")
        selected[sid]=source
    if not selected or len(pack_rows)!=num_packs:
        raise ValueError("validation provenance roster or pack count mismatch")
    seen=set();result=[]
    for index,row in enumerate(pack_rows):
        ids=row.get("sample_ids")
        if row.get("pack")!=index or not isinstance(ids,list):
            raise ValueError("validation pack order/provenance malformed")
        if bool(row.get("padding_only")) != (not ids):
            raise ValueError("padding provenance inconsistent")
        domains=[]
        for sid in ids:
            if sid not in selected or sid in seen:
                raise ValueError("pack has unknown/cross-split/repeated validation ID")
            domains.append(selected[sid]);seen.add(sid)
        result.append(domains)
    if seen!=set(selected):
        raise ValueError("some validation records omitted from pack provenance")
    return result
