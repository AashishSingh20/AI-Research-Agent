
const DATABASE_NAME = "ai_research_agent";
const DATABASE_VERSION = 1;
const REPORT_STORE = "research_reports";


function openDatabase() {
    return new Promise((resolve, reject) => {

        const request = indexedDB.open(
            DATABASE_NAME,
            DATABASE_VERSION
        );

        request.onupgradeneeded = () => {
            const database = request.result;

            if (!database.objectStoreNames.contains(REPORT_STORE)) {

                const store = database.createObjectStore(
                    REPORT_STORE,
                    {
                        keyPath: "report_id"
                    }
                );

                store.createIndex(
                    "created_at",
                    "created_at",
                    {
                        unique: false
                    }
                );
            }
        };

        request.onsuccess = () => {
            const database = request.result;

            database.onversionchange = () => {
                database.close();
            };

            resolve(database);
        };

        request.onerror = () => {
            reject(request.error);
        };

        request.onblocked = () => {
            reject(new Error("Database access is blocked."));
        };
    });
}


async function saveReport(record) {

    const database = await openDatabase();

    try {
        return await new Promise((resolve, reject) => {

            const transaction = database.transaction(
                REPORT_STORE,
                "readwrite"
            );

            const store = transaction.objectStore(
                REPORT_STORE
            );

            transaction.oncomplete = () => {
                resolve(record.report_id);
            };

            transaction.onerror = () => {
                reject(transaction.error);
            };

            transaction.onabort = () => {
                reject(
                    transaction.error ??
                    new Error("Report storage transaction aborted.")
                );
            };

            store.put(record);
        });

    } finally {
        database.close();
    }
}


async function getReports() {

    const database = await openDatabase();

    try {
        return await new Promise((resolve, reject) => {

            const transaction = database.transaction(
                REPORT_STORE,
                "readonly"
            );

            const store = transaction.objectStore(
                REPORT_STORE
            );

            const index = store.index("created_at");

            const request = index.getAll();

            transaction.oncomplete = () => {
                const reports = request.result;

                resolve(reports.reverse());
            };

            transaction.onerror = () => {
                reject(transaction.error);
            };

            transaction.onabort = () => {
                reject(
                    transaction.error ??
                    new Error("Report retrieval transaction aborted.")
                );
            };
        });

    } finally {
        database.close();
    }
}


async function deleteReport(reportId) {

    const database = await openDatabase();

    try {
        return await new Promise((resolve, reject) => {

            const transaction = database.transaction(
                REPORT_STORE,
                "readwrite"
            );

            const store = transaction.objectStore(
                REPORT_STORE
            );

            transaction.oncomplete = () => {
                resolve(reportId);
            };

            transaction.onerror = () => {
                reject(transaction.error);
            };

            transaction.onabort = () => {
                reject(
                    transaction.error ??
                    new Error("Report deletion transaction aborted.")
                );
            };

            store.delete(reportId);
        });

    } finally {
        database.close();
    }
}


export default function(component) {

    const { data, setStateValue } = component;

    let cancelled = false;

    async function executeAction() {

        if (!data?.action || !data?.request_id) {
            return;
        }

        try {
            let result;

            switch (data.action) {

                case "save":
                    result = await saveReport(data.record);
                    break;

                case "load":
                    result = await getReports();
                    break;

                case "delete":
                    result = await deleteReport(data.report_id);
                    break;

                default:
                    throw new Error("Unsupported storage action.");
            }

            if (!cancelled) {
                setStateValue("response", {
                    request_id: data.request_id,
                    action: data.action,
                    success: true,
                    result: result
                });
            }

        } catch (error) {

            console.warn("Report storage operation failed.");

            if (!cancelled) {
                setStateValue("response", {
                    request_id: data.request_id,
                    action: data.action,
                    success: false,
                    error: "Browser report storage operation failed."
                });
            }
        }
    }

    executeAction();

    return () => {
        cancelled = true;
    };
}
