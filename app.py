import sys
sys.path.append("src")
import bm25, dense, fusion, query, ltr, diversity
import streamlit as st
import re

st.title("arXiv Computer Vision Search")
userQuery = st.text_input("Search")

# Phase 2: toggle between the Phase 1 ranking and the learned ranking
ranking = st.radio("Ranking", ["Phase 1 fusion ranking", "Learned ranking"], horizontal=True)
diversify = st.checkbox("Diversify results (MMR)")
if ranking == "Phase 1 fusion ranking":
    model = st.selectbox("Model", ["BM25", "Dense", "Fusion"], index=2)
else:
    model = "Learned"

if userQuery:
    cleanQuery = userQuery.replace("“", '"').replace("”", '"')
    phrases = re.findall(r'"(.*?)"', cleanQuery)  

    tokens = query.processQuery(userQuery)
    fixedQuery = " ".join(tokens)
    resultList = []

    if model == "BM25":
        results = bm25.search(fixedQuery)

        for score, i in results:
            if score > 0:
                resultList.append((score, i))

    elif model == "Dense":
        results = dense.search(fixedQuery, return_scores=True)

        for score, i in results:
            resultList.append((score, i))

    elif model == "Fusion":
        results = fusion.hybrid_search(fixedQuery, top_k=len(bm25.corpusDF))

        for i, score in results:
            resultList.append((score, i))

    elif model == "Learned":
        learned = ltr.learnedSearch(userQuery)

        for k in learned.index:
            resultList.append((learned.loc[k, "score"], learned.loc[k, "doc"]))

    if phrases:
        phraseList = []
        for score, i in resultList:
            allFound = True
            for phrase in phrases:
                if not query.hasPhrase(i, phrase):
                    allFound = False
            if allFound:
                phraseList.append((score, i))
        resultList = phraseList

    # Bonus: re-rank the top 30 for diversity
    if diversify:
        resultList = diversity.mmr(resultList)

    resultList = resultList[:10]
    if not resultList:
        st.write("No results found.")


    for score, i in resultList:
        title = bm25.corpusDF.loc[i, "title"]
        link = bm25.corpusDF.loc[i, "arxiv_id"]
        snippet = bm25.corpusDF.loc[i, "abstract"][:200]

        st.markdown(f"### [{title}]({link})")
        st.write(f"Score: {score:.6f}")

        words = snippet.split()
        highlighted = []
        for word in words: 
            clean = word.lower().strip(".,;:()")
            if clean in tokens: 
                highlighted.append("**" + word + "**")
            else:
                highlighted.append(word)
        st.markdown(" ".join(highlighted) + "...")

        # Phase 2: explain why the learned model ranked this paper here
        if model == "Learned":
            row = learned[learned["doc"] == i].iloc[0]
            parts = ltr.explain(row)
            with st.expander(f"Why this rank? (Phase 1 fusion rank: {row['fusionRank']})"):
                st.write("Pushed this paper **up**:")
                for contribution, name, value in parts[:3]:
                    st.write(f"- {ltr.descriptions[name]} = {value:.2f} → {contribution:+.2f}")
                st.write("Pushed this paper **down**:")
                for contribution, name, value in parts[-2:]:
                    st.write(f"- {ltr.descriptions[name]} = {value:.2f} → {contribution:+.2f}")

        st.divider()

