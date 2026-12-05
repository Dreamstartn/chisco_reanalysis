"""Literature sweep used for chisco_literature_matrix.csv (Scopus Search API + OpenAlex).

Keys are read from the environment only: SCOPUS_API_KEY (Elsevier developer key; full results
usually need an institutional network or insttoken) and OPENALEX_API_KEY. Never hard-code them.
Writes lit_dedup.csv (one row per DOI/title). The study matrix itself was curated by hand from
these records, the abstracts and the full texts that were openly available.
"""
import os, time, json, urllib.parse, urllib.request
import pandas as pd, requests

QUERIES = {
    'chisco': 'TITLE-ABS-KEY(Chisco OR "ds005170")',
    'chinese_imagined_sentence': 'TITLE-ABS-KEY(EEG AND ("imagined speech" OR "inner speech" OR "speech imagery" OR "covert speech") AND (Chinese OR Mandarin) AND (sentence OR semantic))',
    'eeg_semantic_category': 'TITLE-ABS-KEY(EEG AND ("semantic category" OR "semantic decoding" OR "concept decoding") AND (imagined OR "inner speech" OR imagery)) AND PUBYEAR > 2019',
    'riemann_cross_session': 'TITLE-ABS-KEY(EEG AND ("Riemannian" OR "Euclidean alignment") AND ("cross-session" OR "session transfer") AND ("imagined speech" OR "speech imagery" OR "inner speech"))',
    'foundation_inner_speech': 'TITLE-ABS-KEY(EEG AND ("foundation model" OR LaBraM OR CBraMod OR EEGPT OR "large brain model") AND ("imagined speech" OR "inner speech" OR "speech imagery" OR "speech decoding"))',
    'eeg_text_contrastive': 'TITLE-ABS-KEY(EEG AND (contrastive OR CLIP) AND (text OR sentence OR language) AND ("imagined speech" OR "inner speech" OR reading OR semantic)) AND PUBYEAR > 2021',
    'leakage_eeg_split': 'TITLE-ABS-KEY(EEG AND ("data leakage" OR "temporal correlation" OR "block design" OR "session-held-out" OR "cross-session") AND (decoding OR classification) AND (confound OR inflated OR pitfall))',
    'cites_chisco_SC': 'REF("Chisco")',
}
CHISCO_OPENALEX = 'W4404593219'   # doi:10.1038/s41597-024-04114-1


def scopus(q, key, count=25, start=0):
    p = {'query': q, 'count': count, 'start': start, 'view': 'COMPLETE'}
    req = urllib.request.Request('https://api.elsevier.com/content/search/scopus?' + urllib.parse.urlencode(p),
                                 headers={'X-ELS-APIKey': key, 'Accept': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=30))['search-results']


def inv(ab):
    if not ab:
        return None
    return ' '.join(t for _, t in sorted((p, t) for t, ps in ab.items() for p in ps))


def main():
    recs = []
    sk = os.environ.get('SCOPUS_API_KEY')
    if sk:
        for tag, q in QUERIES.items():
            start = 0
            while True:
                sr = scopus(q, sk, start=start); tot = int(sr['opensearch:totalResults'])
                ents = [e for e in sr.get('entry', []) if 'error' not in e]
                recs += [dict(query=tag, title=e.get('dc:title'), year=(e.get('prism:coverDate') or '')[:4], venue=e.get('prism:publicationName'),
                              doi=e.get('prism:doi'), cited=e.get('citedby-count'), abstract=e.get('dc:description')) for e in ents]
                start += 25
                if start >= min(tot, 150) or not ents:
                    break
                time.sleep(0.2)
    ok = os.environ.get('OPENALEX_API_KEY')
    if ok:
        cursor = '*'
        while cursor:
            r = requests.get('https://api.openalex.org/works', params={'filter': f'cites:{CHISCO_OPENALEX}', 'per-page': 100, 'cursor': cursor, 'api_key': ok}, timeout=30).json()
            recs += [dict(query='cites_chisco_OA', title=x['title'], year=str(x['publication_year']), doi=(x.get('doi') or '').replace('https://doi.org/', ''),
                          cited=x['cited_by_count'], abstract=inv(x.get('abstract_inverted_index'))) for x in r['results']]
            cursor = r['meta'].get('next_cursor') if r['results'] else None
    df = pd.DataFrame(recs)
    df['doi'] = df.doi.fillna('').str.lower(); df['key'] = df.doi.where(df.doi != '', df.title.str.lower().str[:80])
    g = df.groupby('key').agg(title=('title', 'first'), year=('year', 'first'), doi=('doi', 'first'),
                              abstract=('abstract', lambda s: next((a for a in s if isinstance(a, str)), None)),
                              queries=('query', lambda s: ';'.join(sorted(set(s)))))
    g.to_csv('lit_dedup.csv'); print(len(df), 'records,', len(g), 'unique')


if __name__ == '__main__':
    main()
