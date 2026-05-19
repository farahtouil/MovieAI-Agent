"""

╔══════════════════════════════════════════════════════════════════╗

║                  CineMaster — Agent IA Cinéphile                ║

║  Projet : Workflow d'Agents IA + Système RAG                    ║

║  Technos : LangChain · Groq (LLaMA 3.3) · ChromaDB · Gradio    ║

╚══════════════════════════════════════════════════════════════════╝

"""



import os

import pandas as pd

import requests

import gradio as gr

from dotenv import load_dotenv



from langchain_chroma import Chroma

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_groq import ChatGroq

from langchain_core.tools import tool

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from langchain_text_splitters import RecursiveCharacterTextSplitter



# ══════════════════════════════════════════════════════════════════

# 1. INITIALISATION

# ══════════════════════════════════════════════════════════════════



load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

OMDB_API_KEY = os.getenv("OMDB_API_KEY")



if not GROQ_API_KEY:

    raise ValueError("❌ GROQ_API_KEY manquante dans .env")

if not OMDB_API_KEY:

    raise ValueError("❌ OMDB_API_KEY manquante dans .env")



llm = ChatGroq(

    model_name="llama-3.1-8b-instant",

    api_key=GROQ_API_KEY,

    temperature=0.3

)



EMBEDDINGS = HuggingFaceEmbeddings(

    model_name="sentence-transformers/all-MiniLM-L6-v2"

)



# ══════════════════════════════════════════════════════════════════

# 2. RAG NETFLIX

# ══════════════════════════════════════════════════════════════════



NETFLIX_CSV_PATH = "NetflixOriginals.csv"



def build_netflix_retriever():

    if not os.path.exists(NETFLIX_CSV_PATH):

        print(f"⚠️  {NETFLIX_CSV_PATH} introuvable — mode sans RAG Netflix activé.")

        return None



    print("📡 Chargement du dataset Netflix Originals...")

    df = pd.read_csv(NETFLIX_CSV_PATH, encoding="latin1").fillna("")



    df["content"] = df.apply(

        lambda r: (

            f"Titre: {r['Title']} | "

            f"Genre: {r['Genre']} | "

            f"Note IMDb: {r['IMDB Score']}/10 | "

            f"Durée: {r['Runtime']} min | "

            f"Langue: {r['Language']} | "

            f"Sortie: {r['Premiere']}"

        ),

        axis=1,

    )



    texts = RecursiveCharacterTextSplitter(

        chunk_size=300, chunk_overlap=30

    ).create_documents(df["content"].tolist())



    persist_dir = "./chroma_netflix"

    if os.path.exists(persist_dir) and os.listdir(persist_dir):

        print("✅ ChromaDB Netflix déjà indexé — chargement rapide.")

        vectorstore = Chroma(persist_directory=persist_dir, embedding_function=EMBEDDINGS)

    else:

        print("⚙️  Indexation ChromaDB Netflix en cours...")

        vectorstore = Chroma.from_documents(texts, EMBEDDINGS, persist_directory=persist_dir)

        print("✅ ChromaDB Netflix créé et persisté.")



    return vectorstore.as_retriever(search_kwargs={"k": 8})





NETFLIX_RETRIEVER = build_netflix_retriever()



# ══════════════════════════════════════════════════════════════════

# 3. RAG UTILISATEUR

# ══════════════════════════════════════════════════════════════════



def build_user_retriever(df: pd.DataFrame):

    df = df.fillna("")

    df.columns = [c.strip().title() for c in df.columns]



    required = {"Title", "Genre", "Status", "Description"}

    missing = required - set(df.columns)

    if missing:

        raise ValueError(

            f"Colonnes manquantes dans ton CSV : {missing}\n"

            f"Colonnes trouvées : {set(df.columns)}"

        )



    df["content"] = df.apply(

        lambda r: (

            f"Titre: {r['Title']} | "

            f"Genre: {r['Genre']} | "

            f"Statut: {r['Status']} | "

            f"Synopsis: {r['Description']}"

        ),

        axis=1,

    )



    texts = RecursiveCharacterTextSplitter(

        chunk_size=500, chunk_overlap=50

    ).create_documents(df["content"].tolist())



    vectorstore = Chroma.from_documents(texts, EMBEDDINGS)

    return vectorstore.as_retriever(search_kwargs={"k": 6})





def watchlist_summary(df: pd.DataFrame) -> str:

    df = df.fillna("")

    df.columns = [c.strip().title() for c in df.columns]



    watched  = df[df["Status"].str.lower().str.contains("watch", na=False) & ~df["Status"].str.lower().str.contains("plan", na=False)]

    to_watch = df[df["Status"].str.lower().str.contains("plan", na=False)]

    genres   = df["Genre"].value_counts().head(3).index.tolist()



    return "\n".join([

        f"📋 **Watchlist chargée — {len(df)} films**",

        f"✅ Déjà vus : **{len(watched)}** · 🕐 À voir : **{len(to_watch)}**",

        f"🎭 Genres principaux : {', '.join(genres) if genres else 'variés'}",

        "",

        "Je suis prêt ! Demande-moi ce soir quoi regarder, ou explore ta liste.",

    ])



# ══════════════════════════════════════════════════════════════════

# 4. OUTILS

# ══════════════════════════════════════════════════════════════════



def make_tools(user_retriever):

    @tool

    def search_user_watchlist(query: str) -> str:

        """

        [OUTIL INTERNE — WATCHLIST PERSONNELLE]

        Cherche dans la liste de films PERSONNELLE de l'utilisateur.

        Utilise pour : films vus, plan to watch, recommandations depuis sa liste.

        """

        if user_retriever is None:

            return "L'utilisateur n'a pas encore uploadé sa watchlist personnelle."

        docs = user_retriever.invoke(query)

        if not docs:

            return "Aucun film trouvé dans la watchlist personnelle."

        return "\n\n".join(doc.page_content for doc in docs)



    @tool

    def search_netflix_database(query: str) -> str:

        """

        [OUTIL INTERNE — BASE NETFLIX ORIGINALS]

        Cherche dans la base de données de 584 Netflix Originals.

        Utilise pour : recommandations externes, films bien notés, genres spécifiques.

        """

        if NETFLIX_RETRIEVER is None:

            return "Base Netflix non disponible."

        docs = NETFLIX_RETRIEVER.invoke(query)

        if not docs:

            return "Aucun film Netflix trouvé."

        return "\n\n".join(doc.page_content for doc in docs)



    @tool

    def get_movie_info(movie_title: str) -> str:

        """

        [OUTIL EXTERNE — API OMDb]

        Récupère en temps réel les informations complètes d'un film depuis internet.

        Utilise pour : note IMDb, réalisateur, acteurs, synopsis fiable.

        """

        url = f"http://www.omdbapi.com/?apikey={OMDB_API_KEY}&t={movie_title}"

        try:

            resp = requests.get(url, timeout=5)

            data = resp.json()

            if data.get("Response") == "True":

                return (

                    f"🎬 {data.get('Title')} ({data.get('Year')})\n"

                    f"⭐ IMDb : {data.get('imdbRating')}/10\n"

                    f"🎞️ Genre : {data.get('Genre')}\n"

                    f"👤 Réalisateur : {data.get('Director')}\n"

                    f"🎭 Acteurs : {data.get('Actors')}\n"

                    f"📝 Synopsis : {data.get('Plot')}"

                )

            return f"Film '{movie_title}' introuvable sur OMDb."

        except requests.exceptions.Timeout:

            return "Délai dépassé."

        except Exception as e:

            return f"Erreur réseau : {str(e)}"



    return [search_user_watchlist, search_netflix_database, get_movie_info]



# ══════════════════════════════════════════════════════════════════

# 5. SYSTEM PROMPT

# ══════════════════════════════════════════════════════════════════



SYSTEM_PROMPT = """Tu es CineMaster 🎬, un agent IA cinéphile expert. Tu parles toujours en Français.



## Outils disponibles

- `search_user_watchlist`  : watchlist PERSONNELLE de l'utilisateur

- `search_netflix_database`: base de 584 Netflix Originals

- `get_movie_info`         : API internet pour détails IMDb



## Logique de décision



▶ Question sur SA liste → search_user_watchlist

▶ Recommandation externe → search_netflix_database  

▶ Infos sur un film précis → get_movie_info

▶ Question complexe → plusieurs outils en séquence



## Règles

- Toujours répondre en Français avec emojis et mise en forme claire

- Expliquer POURQUOI un film correspond à l'utilisateur

- Ne jamais inventer des notes — utiliser get_movie_info

"""



# ══════════════════════════════════════════════════════════════════

# 6. BOUCLE REACT (streaming avec générateur)

# ══════════════════════════════════════════════════════════════════



def run_agent_streaming(question: str, history: list, user_retriever):

    """

    Version générateur de la boucle ReAct.

    Yields (partial_history, is_thinking_step) tuples pour streaming.

    """

    tools     = make_tools(user_retriever)

    llm_bound = llm.bind_tools(tools)

    tool_map  = {t.name: t for t in tools}



    lc_msgs = [SystemMessage(content=SYSTEM_PROMPT)]

    for msg in history:

        if msg["role"] == "user":

            lc_msgs.append(HumanMessage(content=msg["content"]))

        else:

            lc_msgs.append(AIMessage(content=msg["content"]))

    lc_msgs.append(HumanMessage(content=question))



    # Ajouter la question utilisateur immédiatement

    current_history = history + [{"role": "user", "content": question}]



    # Bulle "en train de réfléchir..." initiale

    thinking_bubble = {

        "role": "assistant",

        "content": "⏳ *Analyse en cours...*"

    }

    yield current_history + [thinking_bubble], True



    answer = ""

    tool_steps_md = []



    try:

        for iteration in range(6):

            response = llm_bound.invoke(lc_msgs)



            if not response.tool_calls:

                answer = response.content

                break



            lc_msgs.append(response)



            for tc in response.tool_calls:

                tool_name = tc["name"]

                tool_args = tc["args"]



                # Afficher l'étape en cours dans la bulle

                tool_label = {

                    "search_user_watchlist":   "🗂️ Recherche dans ta watchlist...",

                    "search_netflix_database": "🎬 Recherche dans la base Netflix...",

                    "get_movie_info":           f"🌐 Récupération des infos IMDb...",

                }.get(tool_name, f"🔧 Appel de {tool_name}...")



                tool_steps_md.append(f"**{tool_label}**")

                thinking_content = "\n".join(tool_steps_md) + "\n\n⏳ *Génération de la réponse...*"

                thinking_bubble = {"role": "assistant", "content": thinking_content}

                yield current_history + [thinking_bubble], True



                try:

                    result = tool_map[tool_name].invoke(tool_args)

                except KeyError:

                    result = f"Outil '{tool_name}' inconnu."

                except Exception as e:

                    result = f"Erreur : {str(e)}"



                tool_steps_md[-1] += f" ✅"

                thinking_content = "\n".join(tool_steps_md) + "\n\n⏳ *Génération de la réponse...*"

                thinking_bubble = {"role": "assistant", "content": thinking_content}

                yield current_history + [thinking_bubble], True



                lc_msgs.append(ToolMessage(

                    tool_call_id=tc["id"],

                    name=tool_name,

                    content=str(result)

                ))



        if not answer:

            answer = "Je n'ai pas pu formuler une réponse. Peux-tu reformuler ?"



    except Exception as e:

        answer = f"⚠️ Erreur système : {str(e)}"



    # Réponse finale

    final_history = current_history + [{"role": "assistant", "content": answer}]

    yield final_history, False





# ══════════════════════════════════════════════════════════════════

# 7. FONCTIONS GRADIO

# ══════════════════════════════════════════════════════════════════



def chat_streaming(question, selected_session, sessions_dict, user_retriever):

    """Streaming chat — yields UI updates progressivement."""

    if not question.strip():

        yield "", sessions_dict.get(selected_session, []), sessions_dict

        return



    history = sessions_dict.get(selected_session, [])



    for partial_history, is_thinking in run_agent_streaming(question, history, user_retriever):

        yield "", partial_history, sessions_dict



    # Persister l'historique final

    sessions_dict[selected_session] = partial_history

    yield "", partial_history, sessions_dict





def handle_upload(file, selected_session, sessions_dict, user_retriever):

    if file is None:

        return user_retriever, sessions_dict, sessions_dict.get(selected_session, [])

    try:

        df = pd.read_csv(file.name, encoding="utf-8")

    except UnicodeDecodeError:

        df = pd.read_csv(file.name, encoding="latin1")



    try:

        retriever = build_user_retriever(df)

        summary   = watchlist_summary(df)

        history   = sessions_dict.get(selected_session, [])

        history.append({"role": "assistant", "content": summary})

        sessions_dict[selected_session] = history

        return retriever, sessions_dict, history

    except Exception as e:

        msg = f"❌ Erreur : {str(e)}\n\nLe CSV doit contenir : **Title, Genre, Status, Description**"

        history = sessions_dict.get(selected_session, [])

        history.append({"role": "assistant", "content": msg})

        sessions_dict[selected_session] = history

        return user_retriever, sessions_dict, history





def add_session(new_name, current_session, sessions_dict):

    new_name = new_name.strip()

    if not new_name:

        return gr.update(value=""), gr.update(choices=list(sessions_dict.keys()), value=current_session), sessions_dict

    if new_name not in sessions_dict:

        sessions_dict[new_name] = []

    return gr.update(value=""), gr.update(choices=list(sessions_dict.keys()), value=new_name), sessions_dict





def reset_chat(selected_session, sessions_dict):

    sessions_dict[selected_session] = []

    return [], sessions_dict





def load_session(session_name, sessions_dict):

    return sessions_dict.get(session_name, [])



# ══════════════════════════════════════════════════════════════════

# 8. INTERFACE GRADIO

# ══════════════════════════════════════════════════════════════════



css = """

@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500&display=swap');



body {

    background-color: #0a0a0f !important;

    font-family: 'DM Sans', sans-serif !important;

}

.gradio-container {

    max-width: 980px !important;

    margin: auto !important;

    padding-top: 16px !important;

}

#cm-header {

    text-align: center; padding: 28px 20px;

    background: linear-gradient(135deg, #130a00, #0f0a1e);

    border-radius: 16px; margin-bottom: 16px;

    border: 1px solid #2a1f10;

}

#cm-header h1 {

    color: #e8c06a !important;

    font-family: 'Playfair Display', serif !important;

    font-size: 2.6em; margin: 0; letter-spacing: 2px;

}

#cm-header p {

    color: #7a6a5a; margin: 8px 0 0;

    font-size: 0.82em; text-transform: uppercase; letter-spacing: 1.5px;

}

#cm-header .badges {

    margin-top: 12px; display: flex;

    gap: 8px; justify-content: center; flex-wrap: wrap;

}

#cm-header .badge {

    background: #1e1825; border: 1px solid #2a2035;

    color: #9a8faa; font-size: 11px; padding: 4px 10px;

    border-radius: 20px;

}

button.primary {

    background: linear-gradient(135deg, #c9973a, #8b6020) !important;

    border: none !important; color: white !important;

    font-weight: 600 !important; border-radius: 10px !important;

    transition: opacity 0.2s !important;

}

button.primary:hover { opacity: 0.85 !important; }

button.secondary {

    background: #141018 !important;

    border: 1px solid #2a2035 !important;

    color: #8a7a9a !important; border-radius: 10px !important;

}



/* ── Input bar area ── */

#input-row {

    display: flex;

    align-items: flex-end;

    gap: 8px;

    background: #0f0d14;

    border: 1px solid #2a2035;

    border-radius: 14px;

    padding: 8px 10px;

    margin-top: 8px;

}

#input-row textarea {

    background: transparent !important;

    border: none !important;

    box-shadow: none !important;

    resize: none !important;

    color: #e0d8f0 !important;

    font-size: 14px !important;

    padding: 6px 4px !important;

    min-height: 40px !important;

}

#input-row textarea:focus { outline: none !important; }



#upload-btn-inline {

    min-width: 40px !important;

    height: 40px !important;

    padding: 0 !important;

    background: #1e1825 !important;

    border: 1px solid #2a2035 !important;

    border-radius: 10px !important;

    color: #9a8faa !important;

    font-size: 18px !important;

    cursor: pointer;

    display: flex; align-items: center; justify-content: center;

    flex-shrink: 0;

}

#send-btn-inline {

    min-width: 40px !important;

    height: 40px !important;

    padding: 0 10px !important;

    border-radius: 10px !important;

    flex-shrink: 0;

}



/* Hide default file upload UI chrome */

#csv-upload-hidden .wrap { display: none !important; }

#csv-upload-hidden { display: none !important; }



/* Chips */

.chip-row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }

.chip-btn {

    background: #1a1525 !important;

    border: 1px solid #2a2035 !important;

    color: #c8b8e8 !important;

    font-size: 12px !important;

    padding: 5px 12px !important;

    border-radius: 20px !important;

    transition: all 0.15s !important;

}

.chip-btn:hover {

    background: #241e35 !important;

    border-color: #c9973a !important;

    color: #e8c06a !important;

}

"""



CHIPS = [

    ("🌙 Ce soir ?",    "Quel film me conseilles-tu de regarder ce soir depuis ma liste ?"),

    ("✅ Films vus",    "Liste-moi tous les films que j'ai déjà vus dans ma watchlist"),

    ("🕐 À voir",      "Quels films me reste-t-il à voir dans ma liste ?"),

    ("🎬 Netflix top", "Quels sont les meilleurs Netflix Originals bien notés sur IMDb ?"),

    ("🌍 Hors liste",  "Propose-moi 3 films hors de ma liste selon mes goûts"),

]



with gr.Blocks(css=css, title="CineMaster 🎬") as demo:



    sessions_state  = gr.State({"Session 1": []})

    retriever_state = gr.State(None)



    # ── Header ──

    gr.HTML("""

    <div id="cm-header">

        <h1>🎬 CineMaster</h1>

        <p>Agent IA Cinéphile · RAG + Workflow d'Agents</p>

        <div class="badges">

            <span class="badge">🦙 LLaMA 3.3 70B</span>

            <span class="badge">🗄️ ChromaDB RAG</span>

            <span class="badge">🔗 LangChain</span>

            <span class="badge">🎬 584 Netflix Originals</span>

            <span class="badge">🌐 API OMDb</span>

        </div>

    </div>

    """)



    # ── Sessions ──

    with gr.Row():

        sessions_list = gr.Dropdown(

            choices=["Session 1"], value="Session 1",

            label="🗂️ Session active", scale=2, interactive=True

        )

        new_session_input = gr.Textbox(

            placeholder="Nom de la nouvelle session...",

            label="➕ Nouvelle session", scale=2

        )

        add_session_btn = gr.Button("Créer", variant="primary", scale=1)

        reset_btn       = gr.Button("🗑️ Effacer", variant="secondary", scale=1)



    # ── Chatbot ──

    chatbot = gr.Chatbot(

        label="",

        height=480,

        avatar_images=(None, "🎬"),

        show_label=False,

    )



    # ── Chips ──

    with gr.Row(elem_classes=["chip-row"]):

        chip_btns = []

        for label, _ in CHIPS:

            chip_btns.append(gr.Button(label, size="sm", elem_classes=["chip-btn"]))



    # ── Input bar (message + upload icon + send) ──

    with gr.Row(elem_id="input-row"):
        # Utilisation de gr.UploadButton à la place de gr.Button
        upload_btn = gr.UploadButton(
            "📎", 
            file_types=[".csv"], 
            elem_id="upload-btn-inline", 
            size="sm"
        )
        msg_input  = gr.Textbox(
            label="",
            placeholder="Pose ta question cinéphile... (Ex: Que regarder ce soir ?)",
            lines=1,
            scale=8,
            show_label=False,
            container=False,
        )
        send_btn = gr.Button("↑", variant="primary", elem_id="send-btn-inline", size="sm", scale=1)






    # ── Events ──

    add_session_btn.click(

        add_session,

        [new_session_input, sessions_list, sessions_state],

        [new_session_input, sessions_list, sessions_state]

    )



# Remplace l'ancien événement csv_upload.change par ceci :
    upload_btn.upload(
        handle_upload,
        [upload_btn, sessions_list, sessions_state, retriever_state],
        [retriever_state, sessions_state, chatbot]
    )



    send_btn.click(

        chat_streaming,

        [msg_input, sessions_list, sessions_state, retriever_state],

        [msg_input, chatbot, sessions_state]

    )



    msg_input.submit(

        chat_streaming,

        [msg_input, sessions_list, sessions_state, retriever_state],

        [msg_input, chatbot, sessions_state]

    )



    reset_btn.click(

        reset_chat,

        [sessions_list, sessions_state],

        [chatbot, sessions_state]

    )



    sessions_list.change(

        load_session,

        [sessions_list, sessions_state],

        [chatbot]

    )


# Chips
    def make_chip_handler(prompt_text):
        def handler(session, sessions_dict, retriever):
            # On relaye (yield) toutes les étapes du générateur de streaming
            for outputs in chat_streaming(prompt_text, session, sessions_dict, retriever):
                yield outputs
        return handler

    for btn, (_, prompt) in zip(chip_btns, CHIPS):
        btn.click(
            make_chip_handler(prompt),
            [sessions_list, sessions_state, retriever_state],
            [msg_input, chatbot, sessions_state]
        )



if __name__ == "__main__":

    demo.launch()