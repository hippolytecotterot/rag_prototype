"""
Test de couverture + évaluation LLM du RAG.
Charge les questions depuis questions.txt, interroge le RAG pour chacune,
puis demande à un LLM juge (Claude) de noter chaque réponse de 0 à 10.

Critères de notation :
  10   : réponse correcte et complète
  7-9  : réponse correcte mais incomplète ou légèrement imprécise
  4-6  : le RAG dit "les documents ne me permettent pas de répondre complètement"
         mais fournit quand même des éléments pertinents
  1-3  : réponse très partielle ou hors sujet
  0    : le RAG n'a pas pu répondre du tout / question hors domaine

Lancement :
    python test_coverage.py
    coverage run test_coverage.py && coverage report -m
"""

import csv
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

QUESTIONS_FILE = Path("questions.txt")
JUDGE_MODEL = "claude-opus-4-8"

JUDGE_PROMPT = """Tu es un évaluateur impartial d'un système RAG spécialisé sur l'IA et la désinformation.

Question posée au RAG : {question}
Réponse du RAG : {response}

Attribue une note de 1 à 10 selon ces critères :
- 10 : réponse correcte et complète, bien sourcée
- 7-9 : réponse correcte mais incomplète ou légèrement imprécise
- 4-6 : le RAG indique que ses documents ne lui permettent pas de répondre complètement, mais fournit quand même des éléments pertinents
- 2-3 : réponse très partielle, confuse, ou question totalement hors domaine
- 1 : le RAG n'a pas pu répondre du tout, ou la question était complètement hors du domaine de ses documents

Réponds UNIQUEMENT avec un JSON valide (sans bloc markdown), de la forme :
{{"note": <entier de 1 à 10>, "justification": "<une phrase courte>"}}"""


def load_questions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_response(client: anthropic.Anthropic, question: str, response: str) -> dict:
    prompt = JUDGE_PROMPT.format(question=question, response=response)
    result = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    text = result.content[0].text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"note": -1, "justification": f"Erreur de parsing du juge : {text[:100]}"}


def main():
    from rag import VECTOR_STORE_PATH, build_rag_chain, load_and_index_documents, load_existing_vectorstore

    questions = load_questions(QUESTIONS_FILE)
    print(f"  {len(questions)} question(s) chargée(s) depuis '{QUESTIONS_FILE}'.\n")

    vectorstore = load_existing_vectorstore() if Path(VECTOR_STORE_PATH).exists() else load_and_index_documents()
    chain = build_rag_chain(vectorstore)
    judge = anthropic.Anthropic()

    results = []
    for i, question in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {question}")
        response = chain.invoke(question)
        print(f"  RAG : {response[:150].replace(chr(10), ' ')}...")
        evaluation = judge_response(judge, question, response)
        note = evaluation.get("note", -1)
        justification = evaluation.get("justification", "")
        print(f"  Note : {note}/10 — {justification}\n")
        results.append({"question": question, "response": response, "note": note, "justification": justification})

    csv_path = Path("resultats_coverage.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "reponse", "note"])
        writer.writeheader()
        for r in results:
            writer.writerow({"question": r["question"], "reponse": r["response"], "note": r["note"]})
    print(f"  Résultats sauvegardés dans '{csv_path}'.")

    notes = [r["note"] for r in results if r["note"] >= 0]
    if notes:
        print("=" * 60)
        print(f"  Moyenne : {sum(notes) / len(notes):.1f}/10  ({len(notes)} questions évaluées)")
        print(f"  Min : {min(notes)}/10  |  Max : {max(notes)}/10")

    return results


if __name__ == "__main__":
    main()
