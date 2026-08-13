require("dotenv").config();

const path = require("path");
const express = require("express");
const rateLimit = require("express-rate-limit");
const crypto = require("crypto");
const fs = require("fs");
const { GoogleGenAI } = require("@google/genai");

const app = express();

app.use(express.json({ limit: "1mb" }));

app.use(express.static(path.join(__dirname, "/")));

app.get("/", (req, res) => {
    res.sendFile(path.join(__dirname, "index.html"));
});

const PORT = process.env.PORT || 3000;

const API_AUTH_KEY = process.env.API_AUTH_KEY;

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const geminiClient = GEMINI_API_KEY
    ? new GoogleGenAI({
        apiKey: GEMINI_API_KEY
    })
    : null;

const LLM_TIMEOUT_MS =
    Number(process.env.LLM_TIMEOUT_MS || 60000);


/*
|--------------------------------------------------------------------------
| Load product knowledge
|--------------------------------------------------------------------------
*/

let products;

try {
    const productsFile = fs.readFileSync(
        path.join(__dirname, "products.json"),
        "utf8"
    );

    const parsedProducts = JSON.parse(productsFile);

    /*
     * Supports both:
     *
     * {
     *   "products": [...]
     * }
     *
     * and:
     *
     * [...]
     */

    if (Array.isArray(parsedProducts)) {
        products = parsedProducts;
    } else if (Array.isArray(parsedProducts.products)) {
        products = parsedProducts.products;
    } else {
        throw new Error(
            'products.json must contain either an array or a "products" array.'
        );
    }

    console.log(`Loaded ${products.length} products.`);

} catch (error) {

    console.error(
        "Unable to load products.json:",
        error.message
    );

    process.exit(1);
}


/*
|--------------------------------------------------------------------------
| Create searchable knowledge chunks
|--------------------------------------------------------------------------
*/

function createKnowledgeChunks(products) {

    const chunks = [];

    for (const product of products) {

        const productName = product.name;


        /*
         * Overview
         */

        chunks.push({
            id: `${productName}-overview`,

            product: productName,

            type: "overview",

            content: [
                `Product: ${productName}`,

                `Description: ${
                    product.description || ""
                }`,

                `Overview: ${
                    product.productKnowledge?.overview || ""
                }`,

                `Target audience: ${
                    product.productKnowledge?.targetAudience || ""
                }`,

                `Primary use cases: ${
                    product.productKnowledge?.primaryUseCases
                        ?.join(", ") || ""
                }`
            ].join("\n")
        });


        /*
         * Tags
         */

        if (product.tags?.length) {

            chunks.push({

                id: `${productName}-tags`,

                product: productName,

                type: "tags",

                content:
                    `Product: ${productName}\nTags: ${
                        product.tags.join(", ")
                    }`
            });
        }


        /*
         * Security
         */

        if (product.productKnowledge?.security) {

            chunks.push({

                id: `${productName}-security`,

                product: productName,

                type: "security",

                content: [
                    `Product: ${productName}`,

                    `Security: ${
                        product.productKnowledge.security
                    }`
                ].join("\n")
            });
        }


        /*
         * Pricing
         */

        if (product.pricing) {

            chunks.push({

                id: `${productName}-pricing`,

                product: productName,

                type: "pricing",

                content: [
                    `Product: ${productName}`,

                    `Currency: ${
                        product.pricing.currency || ""
                    }`,

                    "Plans:",

                    JSON.stringify(
                        product.pricing.plans || [],
                        null,
                        2
                    )
                ].join("\n")
            });
        }


        /*
         * Feature comparisons
         */

        if (product.featureComparisons) {

            chunks.push({

                id: `${productName}-comparisons`,

                product: productName,

                type: "feature_comparison",

                content: [
                    `Product: ${productName}`,

                    "Feature comparisons:",

                    JSON.stringify(
                        product.featureComparisons,
                        null,
                        2
                    )
                ].join("\n")
            });
        }


        /*
         * System compatibility
         */

        if (product.systemCompatibility) {

            chunks.push({

                id: `${productName}-compatibility`,

                product: productName,

                type: "compatibility",

                content: [
                    `Product: ${productName}`,

                    "System compatibility:",

                    JSON.stringify(
                        product.systemCompatibility,
                        null,
                        2
                    )
                ].join("\n")
            });
        }


        /*
         * Integration tips
         */

        if (product.integrationTips?.length) {

            chunks.push({

                id: `${productName}-integrations`,

                product: productName,

                type: "integration",

                content: [
                    `Product: ${productName}`,

                    "Integration tips:",

                    product.integrationTips.join("\n")
                ].join("\n")
            });
        }


        /*
         * Technical specifications
         */

        if (product.technicalSpecs) {

            chunks.push({

                id: `${productName}-technical`,

                product: productName,

                type: "technical",

                content: [
                    `Product: ${productName}`,

                    "Technical specifications:",

                    JSON.stringify(
                        product.technicalSpecs,
                        null,
                        2
                    )
                ].join("\n")
            });
        }
    }

    return chunks;
}


const knowledgeChunks =
    createKnowledgeChunks(products);

console.log(
    `Created ${knowledgeChunks.length} knowledge chunks.`
);


/*
|--------------------------------------------------------------------------
| Product directory
|--------------------------------------------------------------------------
|
| This is ALWAYS supplied to the LLM.
|
| It makes sure the model always knows what products
| are available, even when RAG doesn't find a chunk.
|
|--------------------------------------------------------------------------
*/

function createProductDirectory(products) {

    return products
        .map(product => {

            return [
                `Product: ${product.name}`,

                `Description: ${
                    product.description || ""
                }`,

                `Tags: ${
                    product.tags?.join(", ") || ""
                }`
            ].join("\n");

        })
        .join("\n\n");
}


const productDirectory =
    createProductDirectory(products);


/*
|--------------------------------------------------------------------------
| Tokenization
|--------------------------------------------------------------------------
*/

function tokenize(text) {

    return String(text)
        .toLowerCase()
        .replace(/[^\w\s.-]/g, " ")
        .split(/\s+/)
        .filter(Boolean);
}


/*
|--------------------------------------------------------------------------
| Query expansion
|--------------------------------------------------------------------------
|
| Helps simple keyword search understand questions such as:
|
| "Which is cheapest?"
|
| as:
|
| "price pricing cost plans"
|
|--------------------------------------------------------------------------
*/

function expandQuery(query) {

    const synonyms = {

        cheapest: [
            "price",
            "pricing",
            "cost",
            "plans",
            "monthly"
        ],

        cheapest: [
            "price",
            "pricing",
            "cost",
            "plans",
            "monthly"
        ],

        expensive: [
            "price",
            "pricing",
            "cost",
            "plans"
        ],

        cost: [
            "price",
            "pricing",
            "cost",
            "plans"
        ],

        price: [
            "price",
            "pricing",
            "cost",
            "plans"
        ],

        pricing: [
            "price",
            "pricing",
            "cost",
            "plans"
        ],

        compare: [
            "comparison",
            "features",
            "pricing",
            "compatibility"
        ],

        comparison: [
            "compare",
            "features",
            "pricing",
            "compatibility"
        ],

        compatible: [
            "compatibility",
            "windows",
            "mac",
            "android",
            "ios"
        ],

        compatibility: [
            "compatible",
            "windows",
            "mac",
            "android",
            "ios"
        ],

        integrate: [
            "integration",
            "integrations",
            "api"
        ],

        integrations: [
            "integration",
            "api"
        ],

        api: [
            "api",
            "integration",
            "integrations"
        ],

        feature: [
            "features",
            "capabilities",
            "functionality"
        ],

        features: [
            "feature",
            "capabilities",
            "functionality"
        ],

        security: [
            "security",
            "encryption",
            "authentication",
            "sso"
        ]
    };


    const words = tokenize(query);

    const expanded = new Set(words);


    for (const word of words) {

        const relatedWords =
            synonyms[word];

        if (!relatedWords) {
            continue;
        }

        for (const relatedWord of relatedWords) {
            expanded.add(relatedWord);
        }
    }


    return [...expanded];
}


/*
|--------------------------------------------------------------------------
| Detect products mentioned in a query
|--------------------------------------------------------------------------
*/

function getMentionedProducts(query) {

    const normalizedQuery =
        query.toLowerCase();

    return products.filter(product =>
        normalizedQuery.includes(
            product.name.toLowerCase()
        )
    );
}


/*
|--------------------------------------------------------------------------
| Detect question type
|--------------------------------------------------------------------------
*/

function detectQueryType(query) {

    const normalizedQuery =
        query.toLowerCase();

    if (
        /\b(cheapest|least expensive|lowest price|lowest cost)\b/
            .test(normalizedQuery)
    ) {
        return "pricing_comparison";
    }


    if (
        /\b(most expensive|highest price|highest cost)\b/
            .test(normalizedQuery)
    ) {
        return "pricing_comparison";
    }


    if (
        /\b(compare|comparison|difference|differences)\b/
            .test(normalizedQuery)
    ) {
        return "comparison";
    }


    if (
        /\b(products|product list|available products|what do you have|what products)\b/
            .test(normalizedQuery)
    ) {
        return "product_list";
    }


    if (
        /\b(price|pricing|cost|plan|plans|monthly|subscription)\b/
            .test(normalizedQuery)
    ) {
        return "pricing";
    }


    if (
        /\b(compatible|compatibility|operating system|windows|mac|macos|android|ios|linux)\b/
            .test(normalizedQuery)
    ) {
        return "compatibility";
    }


    if (
        /\b(integration|integrate|integrations|api|webhook|sdk)\b/
            .test(normalizedQuery)
    ) {
        return "integration";
    }


    if (
        /\b(feature|features|capability|capabilities|does it do|can it)\b/
            .test(normalizedQuery)
    ) {
        return "feature";
    }


    if (
        /\b(security|encryption|authentication|sso|secure)\b/
            .test(normalizedQuery)
    ) {
        return "security";
    }


    if (
        /\b(spec|specs|technical|technical specs|api|performance)\b/
            .test(normalizedQuery)
    ) {
        return "technical";
    }


    return "general";
}


/*
|--------------------------------------------------------------------------
| Calculate relevance
|--------------------------------------------------------------------------
*/

function calculateRelevance(
    query,
    chunk
) {

    const queryWords =
        expandQuery(query);

    const chunkWords =
        tokenize(chunk.content);

    const querySet =
        new Set(queryWords);

    let score = 0;


    /*
     * Exact word matches
     */

    for (const word of chunkWords) {

        if (querySet.has(word)) {
            score++;
        }
    }


    /*
     * Product name boost
     */

    const normalizedQuery =
        query.toLowerCase();

    const normalizedProduct =
        chunk.product.toLowerCase();

    if (
        normalizedQuery.includes(
            normalizedProduct
        )
    ) {

        score += 25;
    }


    /*
     * Product name word boost
     */

    const productWords =
        tokenize(chunk.product);

    for (const word of productWords) {

        if (
            querySet.has(word) &&
            word.length > 2
        ) {

            score += 8;
        }
    }


    /*
     * Section-specific boosts
     */

    const queryType =
        detectQueryType(query);


    const typeBoosts = {

        pricing: [
            "pricing"
        ],

        pricing_comparison: [
            "pricing"
        ],

        comparison: [
            "feature_comparison",
            "pricing",
            "overview"
        ],

        compatibility: [
            "compatibility"
        ],

        integration: [
            "integration",
            "technical"
        ],

        feature: [
            "overview",
            "feature_comparison"
        ],

        security: [
            "security",
            "technical"
        ],

        technical: [
            "technical",
            "compatibility"
        ],

        product_list: [
            "overview"
        ]
    };


    const boostTypes =
        typeBoosts[queryType] || [];


    if (
        boostTypes.includes(
            chunk.type
        )
    ) {

        score += 15;
    }


    return score;
}


/*
|--------------------------------------------------------------------------
| Retrieve knowledge chunks
|--------------------------------------------------------------------------
*/

function retrieveKnowledgeChunks(
    query,
    topK = 10
) {

    return knowledgeChunks
        .map(chunk => ({

            ...chunk,

            score:
                calculateRelevance(
                    query,
                    chunk
                )

        }))

        .filter(
            chunk =>
                chunk.score > 0
        )

        .sort(
            (a, b) =>
                b.score - a.score
        )

        .slice(0, topK);
}


/*
|--------------------------------------------------------------------------
| Retrieve product knowledge
|--------------------------------------------------------------------------
|
| This is the important part.
|
| We don't rely entirely on keyword matching.
|
|--------------------------------------------------------------------------
*/

function retrieveProductKnowledge(
    query,
    messages = []
) {

    const queryType =
        detectQueryType(query);


    /*
     * Look for products explicitly mentioned
     * in the latest question.
     */

    const mentionedProducts =
        getMentionedProducts(query);


    /*
     * Use recent conversation as additional
     * retrieval context.
     *
     * This helps questions such as:
     *
     * "What about its pricing?"
     * "Does it work on Mac?"
     * "What about the other product?"
     */

    const recentConversation =
        messages
            .slice(-8)
            .map(message =>
                message.content
            )
            .join("\n");


    const retrievalQuery = [
        recentConversation,
        query
    ].join("\n");


    /*
     * Questions involving ALL products.
     *
     * These should not depend on keyword matching.
     */

    if (
        queryType === "product_list" ||
        queryType === "comparison" ||
        queryType === "pricing_comparison"
    ) {

        const requiredTypes = {

            product_list: [
                "overview"
            ],

            comparison: [
                "overview",
                "pricing",
                "feature_comparison",
                "compatibility"
            ],

            pricing_comparison: [
                "pricing"
            ]

        };


        const types =
            requiredTypes[queryType];


        const allProductChunks = [];


        for (const product of products) {

            const productChunks =
                knowledgeChunks.filter(chunk =>
                    chunk.product === product.name &&
                    types.includes(chunk.type)
                );


            allProductChunks.push(
                ...productChunks
            );
        }


        return allProductChunks;
    }


    /*
     * If a product is explicitly mentioned,
     * retrieve relevant chunks for that product.
     */

    if (mentionedProducts.length > 0) {

        const productNames =
            new Set(
                mentionedProducts.map(
                    product =>
                        product.name
                )
            );


        const productSpecificChunks =
            knowledgeChunks.filter(
                chunk =>
                    productNames.has(
                        chunk.product
                    )
            );


        const ranked =
            productSpecificChunks
                .map(chunk => ({
                    ...chunk,
                    score:
                        calculateRelevance(
                            retrievalQuery,
                            chunk
                        )
                }))
                .sort(
                    (a, b) =>
                        b.score - a.score
                );


        /*
         * Give the explicitly named product
         * enough context to answer follow-ups.
         */

        return ranked.slice(0, 8);
    }


    /*
     * Normal RAG retrieval.
     */

    return retrieveKnowledgeChunks(
        retrievalQuery,
        10
    );
}


/*
|--------------------------------------------------------------------------
| Authentication
|--------------------------------------------------------------------------
*/

function authenticate(
    req,
    res,
    next
) {

    if (!API_AUTH_KEY) {

        return res.status(500).json({

            error: {

                type: "configuration_error",

                message:
                    "API_AUTH_KEY is not configured.",

                retryable: false

            }
        });
    }


    const authorization =
        req.headers.authorization;


    if (!authorization) {

        return res.status(401).json({

            error: {

                type: "unauthorized",

                message:
                    "Authorization header is required.",

                retryable: false

            }
        });
    }


    const parts =
        authorization.split(" ");


    const scheme =
        parts[0];

    const token =
        parts.slice(1).join(" ");


    if (
        scheme !== "Bearer" ||
        !token ||
        token !== API_AUTH_KEY
    ) {

        return res.status(401).json({

            error: {

                type: "unauthorized",

                message:
                    "Invalid authorization credentials.",

                retryable: false

            }
        });
    }


    next();
}


/*
|--------------------------------------------------------------------------
| Rate limiting
|--------------------------------------------------------------------------
*/

const chatRateLimiter =
    rateLimit({

        windowMs: 60 * 1000,

        max: 30,

        standardHeaders: true,

        legacyHeaders: false,

        handler: (req, res) => {

            res.status(429).json({

                error: {

                    type: "rate_limit",

                    message:
                        "Too many requests. Please try again later.",

                    retryable: true

                }
            });
        }
    });


app.use(
    "/chat",
    chatRateLimiter
);


/*
|--------------------------------------------------------------------------
| Provider error
|--------------------------------------------------------------------------
*/

class ProviderError extends Error {

    constructor(
        type,
        message,
        status = null
    ) {

        super(message);

        this.name =
            "ProviderError";

        this.type =
            type;

        this.status =
            status;
    }
}


function providerHttpError(
    provider,
    status,
    data
) {

    const message =
        data?.error?.message ||
        data?.message ||
        `${provider} returned HTTP ${status}`;


    if (
        status === 401 ||
        status === 403
    ) {

        return new ProviderError(
            "authorization",
            `${provider} authorization failed.`,
            status
        );
    }


    if (status === 429) {

        return new ProviderError(
            "rate_limit",
            `${provider} rate limit exceeded.`,
            status
        );
    }


    if (
        status === 500 ||
        status === 502 ||
        status === 503 ||
        status === 504
    ) {

        return new ProviderError(
            "unavailable",
            `${provider} is temporarily unavailable.`,
            status
        );
    }


    return new ProviderError(
        "provider_error",
        `${provider}: ${message}`,
        status
    );
}


/*
|--------------------------------------------------------------------------
| Timeout
|--------------------------------------------------------------------------
*/

function createTimeout(
    milliseconds
) {

    const controller =
        new AbortController();


    const timer =
        setTimeout(
            () => controller.abort(),
            milliseconds
        );


    return {

        signal:
            controller.signal,

        cleanup() {
            clearTimeout(timer);
        }

    };
}


/*
|--------------------------------------------------------------------------
| Validate conversation
|--------------------------------------------------------------------------
*/

function validateMessages(
    messages
) {

    if (
        !Array.isArray(messages) ||
        messages.length === 0
    ) {

        return (
            "messages must be a non-empty array."
        );
    }


    for (
        const message of messages
    ) {

        if (
            !message ||
            typeof message !== "object"
        ) {

            return (
                "Each message must be an object."
            );
        }


        if (
            ![
                "user",
                "assistant",
                "system"
            ].includes(message.role)
        ) {

            return (
                "Message role must be user, assistant, or system."
            );
        }


        if (
            typeof message.content !== "string"
        ) {

            return (
                "Message content must be a string."
            );
        }
    }


    return null;
}


/*
|--------------------------------------------------------------------------
| Build system instructions
|--------------------------------------------------------------------------
*/

function buildSystemContext({
    systemPrompt,
    sourceChunks
}) {

    const sections = [];


    /*
     * Application-provided system prompt
     */

    if (systemPrompt) {

        sections.push(systemPrompt);
    }


    /*
     * ALWAYS provide the product directory.
     */

    sections.push(`
AVAILABLE PRODUCTS

The following products are currently available in this knowledge base.

${productDirectory}

Important:
- These are the complete list of available products.
- Do not invent additional products.
- If the user asks what products are available, use this list.
- Product names and descriptions in this directory are authoritative.
`);


    /*
     * Retrieved detailed knowledge
     */

    if (sourceChunks.length > 0) {

        const context =
            sourceChunks
                .map(
                    (chunk, index) => `
SOURCE ${index + 1}
Product: ${chunk.product}
Section: ${chunk.type}
Relevance: ${chunk.score}

${chunk.content}
`
                )
                .join("\n");


        sections.push(`
RETRIEVED PRODUCT KNOWLEDGE

Use the following retrieved information as the authoritative source for detailed product-specific facts.

Do not invent product features, pricing, compatibility, technical specifications, security claims, integrations, or other product information.

If the supplied product knowledge does not contain the answer, say that the information is not available in the product knowledge.

${context}
`);
    }


    return sections.join("\n\n");
}


/*
|--------------------------------------------------------------------------
| Build provider-independent conversation
|--------------------------------------------------------------------------
*/

function buildConversation({
    messages,
    systemPrompt,
    sourceChunks
}) {

    const conversation = [];


    /*
     * Create our complete system context.
     */

    const systemContext =
        buildSystemContext({
            systemPrompt,
            sourceChunks
        });


    conversation.push({

        role: "system",

        content: systemContext

    });


    /*
     * Preserve the complete conversation.
     */

    for (const message of messages) {

        /*
         * System messages supplied in the
         * conversation are included as part
         * of the overall system context.
         */

        if (message.role === "system") {

            continue;
        }


        conversation.push({

            role: message.role,

            content: message.content

        });
    }


    return conversation;
}


/*
|--------------------------------------------------------------------------
| OpenAI
|--------------------------------------------------------------------------
*/

async function callOpenAI({
    model,
    conversation
}) {

    if (!OPENAI_API_KEY) {

        throw new ProviderError(
            "configuration",
            "OPENAI_API_KEY is not configured."
        );
    }


    const timeout =
        createTimeout(
            LLM_TIMEOUT_MS
        );


    try {

        const response =
            await fetch(
                "https://api.openai.com/v1/chat/completions",
                {

                    method: "POST",

                    headers: {

                        "Content-Type":
                            "application/json",

                        "Authorization":
                            `Bearer ${OPENAI_API_KEY}`

                    },

                    body:
                        JSON.stringify({

                            model,

                            messages:
                                conversation

                        }),

                    signal:
                        timeout.signal

                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw providerHttpError(
                "OpenAI",
                response.status,
                data
            );
        }


        const usage =
            data.usage || {};


        return {

            response:
                data.choices?.[0]?.message
                    ?.content || "",

            inputTokens:
                usage.prompt_tokens || 0,

            outputTokens:
                usage.completion_tokens || 0,

            model:
                data.model || model

        };

    } catch (error) {

        if (
            error.name ===
            "AbortError"
        ) {

            throw new ProviderError(
                "unavailable",
                "OpenAI request timed out."
            );
        }


        throw error;

    } finally {

        timeout.cleanup();

    }
}


/*
|--------------------------------------------------------------------------
| Anthropic / Claude
|--------------------------------------------------------------------------
*/

async function callAnthropic({
    model,
    conversation
}) {

    if (!ANTHROPIC_API_KEY) {

        throw new ProviderError(
            "configuration",
            "ANTHROPIC_API_KEY is not configured."
        );
    }


    /*
     * Extract system messages.
     */

    const system =
        conversation
            .filter(
                message =>
                    message.role === "system"
            )
            .map(
                message =>
                    message.content
            )
            .join("\n\n");


    /*
     * Convert remaining messages.
     */

    const rawMessages =
        conversation
            .filter(
                message =>
                    message.role !== "system"
            )
            .map(
                message => ({

                    role:
                        message.role === "assistant"
                            ? "assistant"
                            : "user",

                    content:
                        message.content

                })
            );


    /*
     * Anthropic expects alternating user/assistant
     * messages. Merge consecutive messages of
     * the same role.
     */

    const messages = [];


    for (const message of rawMessages) {

        const previous =
            messages[messages.length - 1];


        if (
            previous &&
            previous.role === message.role
        ) {

            if (
                Array.isArray(previous.content)
            ) {

                previous.content.push({
                    type: "text",
                    text: message.content
                });

            } else {

                previous.content =
                    `${previous.content}\n\n${message.content}`;
            }

        } else {

            messages.push({

                role: message.role,

                content: message.content

            });
        }
    }


    /*
     * Anthropic conversations must begin with
     * a user message.
     */

    if (
        messages.length === 0 ||
        messages[0].role !== "user"
    ) {

        messages.unshift({

            role: "user",

            content:
                "Please use the supplied product knowledge to answer the user's question."

        });
    }


    const timeout =
        createTimeout(
            LLM_TIMEOUT_MS
        );


    try {

        const response =
            await fetch(
                "https://api.anthropic.com/v1/messages",
                {

                    method: "POST",

                    headers: {

                        "Content-Type":
                            "application/json",

                        "x-api-key":
                            ANTHROPIC_API_KEY,

                        "anthropic-version":
                            "2023-06-01"

                    },

                    body:
                        JSON.stringify({

                            model,

                            max_tokens:
                                Number(
                                    process.env
                                        .ANTHROPIC_MAX_TOKENS ||
                                    4096
                                ),

                            system:
                                system || undefined,

                            messages

                        }),

                    signal:
                        timeout.signal

                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw providerHttpError(
                "Anthropic",
                response.status,
                data
            );
        }


        const usage =
            data.usage || {};


        const text =
            Array.isArray(data.content)

                ? data.content
                    .filter(
                        item =>
                            item.type === "text"
                    )
                    .map(
                        item =>
                            item.text
                    )
                    .join("")

                : "";


        return {

            response: text,

            inputTokens:
                usage.input_tokens || 0,

            outputTokens:
                usage.output_tokens || 0,

            model:
                data.model || model

        };

    } catch (error) {

        if (
            error.name ===
            "AbortError"
        ) {

            throw new ProviderError(
                "unavailable",
                "Anthropic request timed out."
            );
        }


        throw error;

    } finally {

        timeout.cleanup();

    }
}


/*
|--------------------------------------------------------------------------
| Google Gemini
|--------------------------------------------------------------------------
*/

async function callGemini({
    model,
    conversation
}) {

    if (!GEMINI_API_KEY) {

        throw new ProviderError(
            "configuration",
            "GEMINI_API_KEY is not configured."
        );
    }

    if (!geminiClient) {

        throw new ProviderError(
            "configuration",
            "Gemini client is not initialized."
        );
    }


    /*
     * The Interactions API accepts a conversation
     * as input.
     *
     * We convert our provider-independent
     * conversation into the format expected
     * by Gemini.
     */

    const input = conversation.map(message => {

        if (message.role === "system") {

            return {
                type: "user_input",
                content: [
                    {
                        type: "text",
                        text:
                            `SYSTEM INSTRUCTIONS:\n\n${message.content}`
                    }
                ]
            };

        }


        if (message.role === "assistant") {

            return {
                type: "model_output",
                content: [
                    {
                        type: "text",
                        text: message.content
                    }
                ]
            };

        }


        return {
            type: "user_input",
            content: [
                {
                    type: "text",
                    text: message.content
                }
            ]
        };

    });


    const timeout =
        createTimeout(
            LLM_TIMEOUT_MS
        );


    try {

        /*
         * Gemini Interactions API
         *
         * This replaces the old:
         *
         * /v1beta/models/{model}:generateContent
         *
         * endpoint.
         */

        const interaction =
            await Promise.race([

                geminiClient.interactions.create({

                    model,

                    input

                }),

                new Promise((_, reject) => {

                    setTimeout(() => {

                        reject(
                            new ProviderError(
                                "unavailable",
                                "Gemini request timed out."
                            )
                        );

                    }, LLM_TIMEOUT_MS);

                })

            ]);


        /*
         * The Interactions API provides the
         * final text through output_text.
         */

        const text =
            interaction.output_text || "";


        /*
         * Usage information.
         *
         * The exact usage fields can vary by
         * SDK/API version, so safely inspect them.
         */

        const usage =
            interaction.usage || {};


        const inputTokens =
            usage.input_tokens ||
            usage.prompt_tokens ||
            0;


        const outputTokens =
            usage.output_tokens ||
            usage.candidates_tokens ||
            0;


        return {

            response:
                text,

            inputTokens,

            outputTokens,

            model:
                interaction.model ||
                model,

            interactionId:
                interaction.id || null

        };

    } catch (error) {

        if (
            error instanceof ProviderError
        ) {

            throw error;

        }


        /*
         * The Google SDK can return HTTP-style
         * errors with different shapes.
         */

        const status =
            error?.status ||
            error?.statusCode ||
            error?.response?.status;


        if (
            status === 401 ||
            status === 403
        ) {

            throw new ProviderError(
                "authorization",
                "Gemini authorization failed.",
                status
            );

        }


        if (
            status === 429
        ) {

            throw new ProviderError(
                "rate_limit",
                "Gemini rate limit exceeded.",
                status
            );

        }


        if (
            status === 500 ||
            status === 502 ||
            status === 503 ||
            status === 504
        ) {

            throw new ProviderError(
                "unavailable",
                "Gemini is temporarily unavailable.",
                status
            );

        }


        throw new ProviderError(
            "provider_error",
            `Gemini: ${
                error?.message ||
                "Unknown Gemini API error."
            }`,
            status || null
        );

    } finally {

        timeout.cleanup();

    }
}


/*
|--------------------------------------------------------------------------
| LLM Router
|--------------------------------------------------------------------------
*/

async function callLLM({
    provider,
    model,
    conversation
}) {

    switch (provider) {

        case "openai":

            return callOpenAI({
                model,
                conversation
            });


        case "anthropic":

            return callAnthropic({
                model,
                conversation
            });


        case "gemini":

            return callGemini({
                model,
                conversation
            });


        default:

            throw new ProviderError(
                "invalid_provider",
                `Unsupported provider: ${provider}`
            );
    }
}


/*
|--------------------------------------------------------------------------
| Model pricing
|--------------------------------------------------------------------------
|
| USD per 1 million tokens.
|
|--------------------------------------------------------------------------
*/

const MODEL_PRICING = {

    "gpt-5": {
        input: 1.25,
        output: 10.00
    },

    "gpt-5-mini": {
        input: 0.25,
        output: 2.00
    },

    "claude-sonnet-4-5": {
        input: 3.00,
        output: 15.00
    },

    "claude-haiku-4-5": {
        input: 1.00,
        output: 5.00
    },

    "gemini-3.6-flash": {
        input: 0,
        output: 0
    },


};


function calculateCost(
    model,
    inputTokens,
    outputTokens
) {

    let mod;
    if (model === 'claude-sonnet-4-5-20250929') {
        mod = 'claude-sonnet-4-5'
    } else if (model === 'gpt-5-2025-08-07') {
        mod = 'gpt-5'
    } else if (model === 'gpt-5-mini-2025-08-07') {
        mod = 'gpt-5-mini'
    } else if (model === 'gemini-3.6-flash') {
        mod = 'gemini-3.6-flash'
    } else if (model === 'claude-haiku-4-5-20251001') {
        mod = 'claude-haiku-4-5'
    }
    const pricing = 
        MODEL_PRICING[mod];

        console.log('pricing:', pricing, MODEL_PRICING, model)


    if (!pricing) {
        return null;
    }


    const inputCost =
        (
            inputTokens /
            1_000_000
        ) *
        pricing.input;


    const outputCost =
        (
            outputTokens /
            1_000_000
        ) *
        pricing.output;


    return Number(
        (
            inputCost +
            outputCost
        ).toFixed(8)
    );
}


/*
|--------------------------------------------------------------------------
| POST /chat
|--------------------------------------------------------------------------
*/

app.post(
    "/chat",
    authenticate,
    async (req, res) => {

        const requestId =
            crypto.randomUUID();


        const startTime =
            process.hrtime.bigint();


        try {

            const {
                provider,
                model,
                messages,
                systemPrompt,
                knowledgeBaseId
            } = req.body;


            /*
             * Provider
             */

            const providers = [
                "openai",
                "anthropic",
                "gemini"
            ];


            if (
                !providers.includes(provider)
            ) {

                return res.status(400).json({

                    error: {

                        type:
                            "invalid_provider",

                        message:
                            "provider must be openai, anthropic, or gemini.",

                        retryable: false

                    },

                    requestId

                });
            }


            /*
             * Model
             */

            if (
                !model ||
                typeof model !== "string"
            ) {

                return res.status(400).json({

                    error: {

                        type:
                            "invalid_model",

                        message:
                            "model is required.",

                        retryable: false

                    },

                    requestId

                });
            }


            /*
             * Messages
             */

            const messageError =
                validateMessages(messages);


            if (messageError) {

                return res.status(400).json({

                    error: {

                        type:
                            "invalid_messages",

                        message:
                            messageError,

                        retryable: false

                    },

                    requestId

                });
            }


            /*
             * Knowledge base
             *
             * Currently we have one local
             * knowledge base: "products".
             */

            const selectedKnowledgeBase =
                knowledgeBaseId || "products";


            if (
                selectedKnowledgeBase !== "products"
            ) {

                return res.status(404).json({

                    error: {

                        type:
                            "knowledge_base_not_found",

                        message:
                            `Knowledge base "${selectedKnowledgeBase}" was not found.`,

                        retryable: false

                    },

                    requestId

                });
            }


            /*
             * Find latest user message.
             */

            const userMessages =
                messages.filter(
                    message =>
                        message.role === "user"
                );


            const latestUserMessage =
                userMessages[
                    userMessages.length - 1
                ];


            if (!latestUserMessage) {

                return res.status(400).json({

                    error: {

                        type:
                            "missing_user_message",

                        message:
                            "At least one user message is required.",

                        retryable: false

                    },

                    requestId

                });
            }


            /*
             * Retrieve product knowledge.
             *
             * IMPORTANT:
             *
             * The retrieval query includes recent
             * conversation history.
             */

            const sourceChunks =
                retrieveProductKnowledge(
                    latestUserMessage.content,
                    messages
                );


            /*
             * Build the final conversation.
             *
             * This contains:
             *
             * 1. System instructions
             * 2. Product directory
             * 3. Retrieved product knowledge
             * 4. Complete conversation
             */

            const conversation =
                buildConversation({

                    messages,

                    systemPrompt,

                    sourceChunks

                });


            /*
             * Call selected LLM.
             */

            const result =
                await callLLM({

                    provider,

                    model,

                    conversation

                });


            /*
             * Latency.
             */

            const endTime =
                process.hrtime.bigint();


            const latency =
                Number(
                    endTime -
                    startTime
                ) / 1_000_000;


            /*
             * Cost.
             */

            const cost =
                calculateCost(
                    result.model,
                    result.inputTokens,
                    result.outputTokens
                );


            /*
             * Add assistant response to
             * conversation.
             */

            const assistantMessage = {

                role: "assistant",

                content:
                    result.response

            };


            const updatedMessages = [

                ...messages,

                assistantMessage

            ];


            /*
             * Return response.
             */

            return res.status(200).json({

                messages:
                    updatedMessages,

                message:
                    assistantMessage,

                inputTokens:
                    result.inputTokens,

                outputTokens:
                    result.outputTokens,

                cost,

                model:
                    result.model,

                provider,

                latency:
                    Math.round(latency),

                knowledgeBaseId:
                    selectedKnowledgeBase,

                /*
                 * Return the actual detailed
                 * knowledge used for debugging.
                 */

                sourceChunks:
                    sourceChunks.map(
                        chunk => ({

                            id:
                                chunk.id,

                            product:
                                chunk.product,

                            type:
                                chunk.type,

                            score:
                                chunk.score,

                            content:
                                chunk.content

                        })
                    ),

                /*
                 * Useful debugging information.
                 */

                availableProducts:
                    products.map(
                        product =>
                            product.name
                    ),

                requestId

            });

        } catch (error) {

            console.error(
                `[${requestId}]`,
                error
            );


            if (
                error instanceof ProviderError &&
                error.type === "rate_limit"
            ) {

                return res.status(429).json({

                    error: {

                        type:
                            "provider_rate_limit",

                        message:
                            error.message,

                        retryable: true

                    },

                    requestId

                });
            }


            if (
                error instanceof ProviderError &&
                error.type === "authorization"
            ) {

                return res.status(502).json({

                    error: {

                        type:
                            "provider_authorization_error",

                        message:
                            error.message,

                        retryable: false

                    },

                    requestId

                });
            }


            if (
                error instanceof ProviderError &&
                error.type === "unavailable"
            ) {

                return res.status(503).json({

                    error: {

                        type:
                            "llm_unavailable",

                        message:
                            error.message,

                        retryable: true

                    },

                    requestId

                });
            }


            if (
                error instanceof ProviderError &&
                error.type === "configuration"
            ) {

                return res.status(500).json({

                    error: {

                        type:
                            "configuration_error",

                        message:
                            error.message,

                        retryable: false

                    },

                    requestId

                });
            }


            if (
                error instanceof ProviderError &&
                error.type === "invalid_provider"
            ) {

                return res.status(400).json({

                    error: {

                        type:
                            "invalid_provider",

                        message:
                            error.message,

                        retryable: false

                    },

                    requestId

                });
            }


            return res.status(500).json({

                error: {

                    type:
                        "internal_error",

                    message:
                        "An unexpected error occurred.",

                    retryable: true

                },

                requestId

            });
        }
    }
);


/*
|--------------------------------------------------------------------------
| Health endpoint
|--------------------------------------------------------------------------
*/

app.get(
    "/health",
    (req, res) => {

        res.json({

            status: "ok",

            productsLoaded:
                products.length,

            availableProducts:
                products.map(
                    product =>
                        product.name
                ),

            knowledgeChunks:
                knowledgeChunks.length

        });

    }
);


/*
|--------------------------------------------------------------------------
| Start server
|--------------------------------------------------------------------------
*/

app.listen(
    PORT,
    () => {

        console.log(
            `Server running at http://localhost:${PORT}`
        );

        console.log(
            `Available products: ${
                products
                    .map(product => product.name)
                    .join(", ")
            }`
        );

    }
);