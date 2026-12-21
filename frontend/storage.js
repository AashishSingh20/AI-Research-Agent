const QUESTION_STORAGE_KEY =
    "ai_research_agent.research_question.v1";


function readQuestion() {
    try {
        return localStorage.getItem(QUESTION_STORAGE_KEY) ?? "";
    } catch (error) {
        console.warn("Research question could not be restored.");
        return "";
    }
}


function saveQuestion(question) {
    if (typeof question !== "string") {
        return false;
    }

    try {
        if (question === "") {
            localStorage.removeItem(QUESTION_STORAGE_KEY);
        } else {
            localStorage.setItem(
                QUESTION_STORAGE_KEY,
                question
            );
        }

        return true;

    } catch (error) {
        console.warn("Research question could not be saved.");
        return false;
    }
}


export default function(component) {
    const { data, setStateValue } = component;

    if (data?.action === "restore") {
        setStateValue("restored_question", readQuestion());

    } else if (data?.action === "save") {
        saveQuestion(data.question);
    }
}
