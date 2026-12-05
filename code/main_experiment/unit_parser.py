import re
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

def format_tokens(fmt):
    """Lex Excel operators; quoted/escaped/% spacing/repeat characters are literal."""
    sections=[];text='';ops=0;literals=0;condition=False;quoted=False;bad=False;i=0
    while i<len(fmt):
        c=fmt[i]
        if c=='"':
            quoted=not quoted;i+=1;continue
        if quoted:
            literals+=c=='%';i+=1;continue
        if c in ('\\','_','*'):
            if i+1>=len(fmt):bad=True;i+=1;continue
            literals+=fmt[i+1]=='%';i+=2;continue
        if c=='[':
            end=fmt.find(']',i+1)
            if end<0:bad=True;break
            block=fmt[i+1:end];condition|=bool(re.match(r'^[<>=]',block));i=end+1;continue
        if c==';':
            sections.append({'operator_count':ops,'literal_percent_count':literals,'condition':condition,'tokens':text})
            text='';ops=0;literals=0;condition=False;i+=1;continue
        if c=='%':ops+=1
        else:text+=c
        i+=1
    sections.append({'operator_count':ops,'literal_percent_count':literals,'condition':condition,'tokens':text})
    bad|=quoted or len(sections)>4
    numeric=sections[:3] if len(sections)==4 else sections
    counts={s['operator_count'] for s in numeric}
    # Empty numeric sections hide a value: they do not support a scale declaration.
    empty=any(not s['tokens'].strip() and s['operator_count']==0 and s['literal_percent_count']==0 for s in numeric)
    conditional=any(s['condition'] for s in numeric)
    if bad or empty or conditional or len(counts)!=1 or any(n>1 for n in counts):kind='ambiguous_or_conditional'
    elif counts=={1}:kind='excel_percent_operator'
    elif sum(s['literal_percent_count'] for s in numeric)>0:kind='literal_percent_no_operator'
    elif fmt.strip().lower()=='general':kind='general'
    else:
        numeric_like=all(bool(re.search(r'[0#?]',s['tokens'])) and not re.search(r'[a-zA-Z@]',s['tokens']) for s in numeric)
        kind='ordinary_numeric' if numeric_like else 'unsupported_nonpercent_format'
    return {'kind':kind,'sections':sections,'unescaped_percent_operators':[s['operator_count'] for s in numeric],
            'literal_percent_count':sum(s['literal_percent_count'] for s in sections),'conditional':conditional,'malformed':bool(bad)}

def percent_unit(s):
    return '%' in s or bool(re.search(r'\bper\s*cent\b|\bpercent(?:age)?\b',s,re.I))

def colno(ref):
    out=0
    for c in re.match(r'[A-Z]+',ref).group():out=out*26+ord(c)-64
    return out

def letters(n):
    out=''
    while n:n,r=divmod(n-1,26);out=chr(65+r)+out
    return out

def state(cell,shared_strings=None):
    if cell is None:return 'missing'
    v=cell.find('s:v',NS);inline=cell.find('s:is',NS)
    formula=cell.find('s:f',NS) is not None
    if (v is None or v.text in (None,'')) and inline is None:return 'missing'
    typ=cell.attrib.get('t','n')
    if formula:return 'numeric_cached_formula_present' if typ=='n' and v is not None and v.text not in (None,'') else 'formula_nonnumeric_or_uncached'
    if typ=='s' and shared_strings is not None and v is not None:
        literal=shared_strings[int(v.text)]
        if not literal.strip():return 'missing_text_whitespace'
    return 'numeric_present' if typ=='n' else 'non_numeric_present'

def classify(fmt,unit_rows,present):
    token=format_tokens(fmt);nonblank=sorted({str(u['unit']).strip() for u in unit_rows if str(u['unit']).strip()})
    perc=bool(nonblank) and all(percent_unit(u) for u in nonblank)
    conflict=bool(nonblank) and any(not percent_unit(u) for u in nonblank)
    flags=[]
    if len(nonblank)>1:flags.append('multiple_exact_unit_strings_semantic_review')
    if not unit_rows:flags.append('no_exact_city_field_Codebook_record')
    elif not nonblank:flags.append('exact_Codebook_units_blank')
    if conflict:flags.append('exact_Codebook_nonpercentage_unit_conflict')
    if token['kind']=='excel_percent_operator' and not conflict:
        factor=1;resolution='excel_percent_storage_fraction';verified=True
    elif perc and token['kind'] in ('general','ordinary_numeric','literal_percent_no_operator'):
        factor=100;resolution='proposed_Codebook_display_percent_convention';verified=False
        flags.append('ordinary_numeric_percent_storage_not_independently_proven')
    else:
        factor=None;resolution='unresolved_metadata';verified=False;flags.append('source_storage_scale_unresolved')
    if present not in ('missing','missing_text_whitespace','numeric_present','numeric_cached_formula_present'):
        factor=None;resolution='unresolved_nonnumeric_source';verified=False;flags.append(present)
    proposal=factor
    if present in ('missing','missing_text_whitespace'):
        factor=1;resolution='declared_missing_export_canonical_fraction';verified=False
    return {'number_format_class':token['kind'],'format_parse':token,'exact_nonblank_units':nonblank,
            'source_storage_divisor_proposal':proposal,'raw_per_canonical_divisor':factor,
            'resolution':resolution,'source_scale_independently_verified':verified,
            'declared_export_unit':'canonical_fraction' if present in ('missing','missing_text_whitespace') else None,'ambiguity_flags':flags}
