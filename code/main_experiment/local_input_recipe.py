"""Rebuild exact source-unit metadata and Boolean masks from the local workbook.

No report observations, row identities, unit grid or test arrays are distributed.
Only source-format rules, registered seeds and integrity hashes are code/config.
"""
from pathlib import Path
from collections import defaultdict
import ast,json,xml.etree.ElementTree as ET,zipfile
ROOT=Path(__file__).resolve().parents[2]
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def unit_document(rt,source,raw):
 import unit_parser as parser
 features=list(source.features);row_ids=source.city.city_code.astype(str).tolist();pct=rt.unit.percentage_columns(source);compiled=[]
 with zipfile.ZipFile(raw) as z:
  wb=ET.fromstring(z.read('xl/workbook.xml'));rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'));targets={r.attrib['Id']:r.attrib['Target'] for r in rels};paths={}
  for s in wb.find('s:sheets',NS):
   p=targets[s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']];paths[s.attrib['name']]=p.lstrip('/') if p.startswith('/') else 'xl/'+p
  ss=ET.fromstring(z.read('xl/sharedStrings.xml'));strings=[''.join(t.text or '' for t in si.iter('{'+NS['s']+'}t')) for si in ss]
  def text(c):
   if c is None:return ''
   typ=c.attrib.get('t','n');v=c.find('s:v',NS)
   if typ=='s':return strings[int(v.text)] if v is not None and v.text else ''
   if typ=='inlineStr':return ''.join(t.text or '' for t in c.iter('{'+NS['s']+'}t'))
   return '' if v is None or v.text is None else v.text
  city=ET.fromstring(z.read(paths['City dataset']));row_nodes={int(r.attrib['r']):r for r in city.find('s:sheetData',NS)};rows={i:{parser.colno(c.attrib['r']):c for c in r} for i,r in row_nodes.items()};headers={text(c).strip():j for j,c in rows[1].items() if text(c).strip()}
  cb=ET.fromstring(z.read(paths['Codebook']));cbrows=list(cb.find('s:sheetData',NS));ch={text(c).strip():parser.colno(c.attrib['r']) for c in cbrows[0]};evidence=defaultdict(list)
  for rr in cbrows[1:]:
   cells={parser.colno(c.attrib['r']):c for c in rr};field=text(cells.get(ch['measurement'])).strip();unit=text(cells.get(ch['units'])).strip();code=text(cells.get(ch['city_code'])).strip()
   if field:evidence[(code,field)].append({'Codebook_row':int(rr.attrib['r']),'unit':unit})
  styles=ET.fromstring(z.read('xl/styles.xml'));xfs=list(styles.find('s:cellXfs',NS));nf=styles.find('s:numFmts',NS);formats={int(x.attrib['numFmtId']):x.attrib['formatCode'] for x in nf} if nf is not None else {};builtin={0:'General',1:'0',2:'0.00',3:'#,##0',4:'#,##0.00',9:'0%',10:'0.00%',11:'0.00E+00',12:'# ?/?',13:'# ??/??',49:'@'};colstyles={}
  for co in city.findall('s:cols/s:col',NS):
   if 'style' in co.attrib:
    for j in range(int(co.attrib['min']),int(co.attrib['max'])+1):colstyles[j]=int(co.attrib['style'])
  for j,feature in enumerate(features):
   if not pct[j]:continue
   column=headers[feature]
   for i,row_id in enumerate(row_ids):
    excel=i+2;c=rows[excel].get(column);rn=row_nodes[excel];index=int(c.attrib['s']) if c is not None and 's' in c.attrib else None
    if index is None and rn.attrib.get('customFormat')=='1' and 's' in rn.attrib:index=int(rn.attrib['s'])
    if index is None:index=colstyles.get(column,0)
    number=int(xfs[index].attrib.get('numFmtId',0));fmt=formats.get(number,builtin.get(number,f'UNSUPPORTED_BUILTIN_FORMAT_{number}'));present=parser.state(c,strings);er=evidence[(row_id,feature)];d=parser.classify(fmt,er,present)
    # The registered exception follows the source's declared percentage-point
    # convention, never a threshold applied to the numeric observation.
    if feature=='waste_collection_coverage_total_percent_of_population' and row_id=='valp':
     if d['raw_per_canonical_divisor']!=100:raise RuntimeError('Registered source-format exception changed')
     d['resolution']='source_documented_percentage_points';d['source_scale_independently_verified']=True
    numeric=present in ('numeric_present','numeric_cached_formula_present')
    if numeric!=bool(source.observed_mask[i,j]) or d['raw_per_canonical_divisor'] not in (1,100) or (numeric and not d['source_scale_independently_verified']):raise RuntimeError('Unresolved or changed percentage storage; do not guess units')
    record={'source_cell':f'City dataset!{parser.letters(column)}{excel}','resolution':d['resolution'],'number_format':fmt,'Codebook_rows':json.dumps([u['Codebook_row'] for u in er],ensure_ascii=False),'exact_nonblank_units':json.dumps(d['exact_nonblank_units'],ensure_ascii=False),'declared_export_unit':d['declared_export_unit'] or ''}
    compiled.append({'row_index':i,'row_id':row_id,'feature':feature,'status':rt.codec.RESOLVED if numeric else rt.codec.EXPORT,'raw_per_canonical':float(d['raw_per_canonical_divisor']),'evidence':json.dumps(record,sort_keys=True),'value_used_for_unit_decision':False})
 doc={'version':rt.codec.VERSION,'status':'complete_static_unit_authority','workbook_sha256':'e714edabb34808985539a368b30638216326a08ae211898a63f16614374e6fc9','features':features,'row_ids':row_ids,'raw_values_sha256':rt.codec.array_sha(source.raw_values.to_numpy(float)),'continuous_percentage_features':[f for f,b in zip(features,pct) if b],'unresolved_cells':[],'factor_decision_uses_numeric_response_values':False,'cells':compiled,'independent_unit_manifest_file_sha256':'e30438e809d797d355409303c070dc6d2b6d17d3508a18a7b9e92ed804e00a4c','independent_factor_table_file_sha256':'26f82fa157311f6a6d1fc3c4e04a2a1d928ae211c90047636bfecc1b9512afac'}
 if rt.codec.object_sha(doc)!='3ef3dcb101ff10effaec39d2d23fc728de3e944556c91c138cdda5efe51b0528':raise RuntimeError('Locally rebuilt unit map differs from the registered format/Codebook authority')
 return doc
def masks(rt,schema,task):
 names={'legacy_cells':('code/ecowaste_core.py','make_random_mask'),'source_grouped':('code/supplemental_20261030/fields.py','grouped_mask')};path,name=names[task['protocol']];source=ROOT/path;node=next(n for n in ast.parse(source.read_text('utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name==name)
 node.returns=None
 for arg in node.args.args:arg.annotation=None
 if name=='make_random_mask':node.args.defaults[-1]=ast.Constant(11)
 ns={'np':rt.np,'defaultdict':defaultdict};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source)+'::registered_boolean_function','exec'),ns);test=ns[name](schema,.20,task['seed']);fixed=rt.np.asarray(schema.observed_mask,bool)&~test;return test,fixed
