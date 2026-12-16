"""Run with streamlit run recom_app.py in the folder containing clean_movies.csv."""

from pathlib import Path

import pandas as pd
import streamlit as st
from fuzzywuzzy import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


CSV_PATH = Path(__file__).with_name("clean_movies.csv")


def build_catalog(source):
    """Load the two movie columns and fit the genre model once per catalog."""
    movies = pd.read_csv(source, dtype=str, keep_default_na=False)
    movies.columns = movies.columns.str.strip().str.lower()
    if not {"title", "genres"}.issubset(movies.columns):
        raise ValueError("The CSV needs columns named title and genres.")

    movies = movies[["title", "genres"]].copy()
    movies["title"] = movies["title"].str.strip()
    movies["genres"] = movies["genres"].str.strip()
    valid = movies["title"].ne("") & movies["genres"].str.contains(r"\w{2,}")
    valid &= movies["genres"].str.casefold().ne("(no genres listed)")
    movies = movies[valid].drop_duplicates("title").reset_index(drop=True)
    if len(movies) < 2:
        raise ValueError("Include at least two different movie titles with genres.")

    # Keep original titles for display. Also index "Matrix, The (1999)" as "The Matrix".
    names = movies["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True)
    names = names.str.replace(r"\s+\(.*$", "", regex=True)
    movies["search_name"] = names.str.replace(
        r"^(.*), (The|A|An)$", r"\2 \1", regex=True
    )
    matrix = TfidfVectorizer().fit_transform(movies["genres"])
    model = NearestNeighbors(metric="cosine", n_neighbors=min(6, len(movies)))
    model.fit(matrix)
    return movies, matrix, model


@st.cache_resource(show_spinner="Loading movies…", max_entries=1)
def load_local_catalog(path, modified_ns):
    # The modification time invalidates the cache when the CSV changes.
    return build_catalog(path)


def load_catalog():
    if CSV_PATH.is_file():
        return load_local_catalog(CSV_PATH, CSV_PATH.stat().st_mtime_ns)

    st.error("The movie catalog is missing. Place clean_movies.csv beside recom_app.py.")
    st.stop()


def get_recommendations(query, movies, matrix, model):
    """Find an exact or fuzzy title match and up to five similar movies."""
    titles = movies["title"]
    simple = movies["search_name"]
    exact = titles.str.casefold().eq(query.casefold())
    if not exact.any():
        exact = simple.str.casefold().eq(query.casefold())
    if not exact.any():
        year = titles.str.extract(r"( \(\d{4}\))$", expand=False).fillna("")
        exact = (simple + year).str.casefold().eq(query.casefold())
    if exact.any():
        index = int(exact.idxmax())
    else:
        result = process.extractOne(query, simple, scorer=fuzz.ratio)
        if result is None or result[1] < 60:
            return None, []
        index = result[2]

    neighbors = model.kneighbors(matrix[index], return_distance=False)[0]
    # Movies with identical genres may tie, so the match can appear anywhere.
    picks = [i for i in neighbors if i != index][:5]
    return titles.iloc[index], titles.iloc[picks].tolist()


def main():
    st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")
    st.title("🎬 Movie Recommendation System")
    st.caption("Find up to five movies with genres similar to a film you like.")
    try:
        movies, matrix, model = load_catalog()
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.error("Could not read the catalog. Use a UTF-8, comma-separated CSV file.")
        return
    except ValueError as error:
        st.error(str(error))
        return

    st.caption(f"{len(movies):,} titles · [MovieLens data from GroupLens](https://grouplens.org/datasets/movielens/25m/)")
    with st.form("search"):
        query = st.text_input("Movie title", placeholder="e.g. Toy Story (1995)")
        search = st.form_submit_button("Find similar movies", type="primary")
    if not search:
        return
    query = query.strip()
    if not query or not any(char.isalnum() for char in query):
        st.warning("Enter a movie title to search.")
        return
    matched, picks = get_recommendations(query, movies, matrix, model)
    if matched is None:
        st.warning("No close match. Check the spelling or try another title.")
        return

    st.text(f"Matched title · {matched}")
    st.subheader("Similar movies")
    for rank, title in enumerate(picks, start=1):
        st.text(f"{rank}.  {title}")


if __name__ == "__main__":
    main()
