"""
BM25 Information Retrieval System
=================================
A professional IR system implementing the BM25/BM25+ ranking algorithm 
with lemmatization, document length normalization, and educational features.

Author: For IR Project Demonstration
"""

import math
import os
import logging
from typing import List, Dict, Any, Optional
from functools import lru_cache

from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="BM25 Information Retrieval System",
    description="A professional IR system demonstrating BM25 ranking algorithm with lemmatization",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

lemmatizer = WordNetLemmatizer()
try:
    STOPWORDS = set(stopwords.words('english'))
except:
    STOPWORDS = {
        "a", "an", "the", "and", "or", "but", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "must", "shall",
        "can", "need", "to", "of", "in", "for", "on", "with", "at", "by",
        "from", "up", "about", "into", "through", "during", "before", "after"
    }

CATEGORIES = ["Programming", "AI/ML", "Web", "Database", "Cloud", "Data Science", "Security", "Mobile"]

DOCUMENTS = [
    {
        "id": 1,
        "title": "Java Programming Fundamentals",
        "content": "Java is a high-level, class-based programming language designed to have as few implementation dependencies as possible. It is a general-purpose programming language intended to let application developers write once, run anywhere. Java applications are typically compiled to bytecode that can run on any Java virtual machine regardless of the underlying computer architecture. Java supports multithreading, networking, and graphical user interfaces.",
        "category": "Programming",
        "difficulty": "Intermediate"
    },
    {
        "id": 2,
        "title": "Python Programming Language",
        "content": "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Python is dynamically typed and garbage-collected. It supports multiple programming paradigms, including structured, procedural, reflective, object-oriented and functional programming. Python is widely used in data science and machine learning.",
        "category": "Programming",
        "difficulty": "Beginner"
    },
    {
        "id": 3,
        "title": "Artificial Intelligence Overview",
        "content": "Artificial intelligence is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans or animals. Current AI applications include advanced web search engines, autonomous vehicles, conversational bots, and recommendation systems. AI is transforming the technology industry and creating new opportunities in healthcare, finance, and education.",
        "category": "AI/ML",
        "difficulty": "Advanced"
    },
    {
        "id": 4,
        "title": "Web Development Basics",
        "content": "Web development is the work involved in developing web sites for the internet or private networks. Web development can range from developing a simple single static page of plain text to complex web applications, electronic businesses, and social network services. It includes web design, web content development, client-side scripting, server-side scripting, and database management.",
        "category": "Web",
        "difficulty": "Beginner"
    },
    {
        "id": 5,
        "title": "JavaScript Programming",
        "content": "JavaScript is a programming language that is one of the core technologies of the World Wide Web, alongside HTML and CSS. As of 2023, 98.7% of websites use JavaScript for the client side of the webpage. It is a high-level, just-in-time compiled programming language that conforms to the ECMAScript specification. JavaScript enables interactive web pages and is an essential part of web applications.",
        "category": "Programming",
        "difficulty": "Intermediate"
    },
    {
        "id": 6,
        "title": "Machine Learning Fundamentals",
        "content": "Machine learning is a field of inquiry devoted to understanding and building methods that learn, that is, methods that leverage data to improve performance on some set of tasks. It is seen as a part of artificial intelligence. Machine learning algorithms build a model based on sample data, known as training data, in order to make predictions or decisions without being explicitly programmed to do so.",
        "category": "AI/ML",
        "difficulty": "Advanced"
    },
    {
        "id": 7,
        "title": "React Frontend Framework",
        "content": "React is a free and open-source front-end JavaScript library for building user interfaces based on components. It is maintained by Meta and a community of individual developers and companies. React can be used to develop single-page, mobile, or server-rendered applications with frameworks like Next.js. It allows developers to create large web applications that can change data without reloading the page.",
        "category": "Web",
        "difficulty": "Intermediate"
    },
    {
        "id": 8,
        "title": "Database Systems and SQL",
        "content": "A database is an organized collection of structured information, or data, typically stored electronically in a computer system. A database management system is a software application used to store, retrieve, query, and manage data. The most common type of database is a relational database, which organizes data into tables with rows and columns. SQL is the most popular query language for databases.",
        "category": "Database",
        "difficulty": "Intermediate"
    },
    {
        "id": 9,
        "title": "Data Science and Analytics",
        "content": "Data science is an interdisciplinary field that uses scientific methods, processes, algorithms and systems to extract knowledge and insights from noisy, structured and unstructured data. It incorporates mathematics, statistics, programming, data engineering, visualization, and modeling. Data scientists combine skills in statistics and programming to find patterns in data.",
        "category": "Data Science",
        "difficulty": "Advanced"
    },
    {
        "id": 10,
        "title": "Cloud Computing Services",
        "content": "Cloud computing is the on-demand availability of computer system resources, especially data storage and computing power, without direct active management by the user. Large clouds often have functions distributed over multiple locations, each of which is a data center. Cloud computing relies on sharing of resources to achieve coherence and economies of scale. Popular cloud services include AWS, Azure, and Google Cloud.",
        "category": "Cloud",
        "difficulty": "Intermediate"
    },
    {
        "id": 11,
        "title": "TypeScript Language",
        "content": "TypeScript is a programming language developed and maintained by Microsoft. It is a strict syntactical superset of JavaScript and adds optional static typing to the language. TypeScript is designed for development of large applications and transcompiles to JavaScript. It provides type safety, interfaces, generics, and improved tooling for enterprise-scale applications.",
        "category": "Programming",
        "difficulty": "Intermediate"
    },
    {
        "id": 12,
        "title": "Deep Learning Neural Networks",
        "content": "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised. Deep learning architectures such as deep neural networks, deep belief networks, deep reinforcement learning, recurrent neural networks and convolutional neural networks have been applied to fields including computer vision, speech recognition, and machine translation.",
        "category": "AI/ML",
        "difficulty": "Advanced"
    },
    {
        "id": 13,
        "title": "Node.js Backend Development",
        "content": "Node.js is an open-source, cross-platform JavaScript runtime environment that executes JavaScript code outside a web browser. Node.js lets developers use JavaScript to write command line tools and for server-side scripting. The ability to run JavaScript on both the server and the client means that code can be shared between the two environments, making development more efficient.",
        "category": "Web",
        "difficulty": "Intermediate"
    },
    {
        "id": 14,
        "title": "MongoDB NoSQL Database",
        "content": "MongoDB is a source-available cross-platform document-oriented database program. Classified as a NoSQL database program, MongoDB uses JSON-like documents with optional schemas. MongoDB is developed by MongoDB Inc. and is known for its flexibility, scalability, and ability to handle large volumes of unstructured data. It supports indexing, replication, and horizontal scaling.",
        "category": "Database",
        "difficulty": "Intermediate"
    },
    {
        "id": 15,
        "title": "Cybersecurity Fundamentals",
        "content": "Cybersecurity is the practice of protecting systems, networks, and programs from digital attacks. These cyberattacks are usually aimed at accessing, changing, or destroying sensitive information; extorting money from users; or interrupting normal business processes. Implementing effective cybersecurity measures is particularly challenging today because there are more devices than people, and attackers are becoming more innovative.",
        "category": "Security",
        "difficulty": "Advanced"
    },
    {
        "id": 16,
        "title": "Flutter Mobile Development",
        "content": "Flutter is an open-source UI software development kit created by Google. It is used to develop cross-platform applications for Android, iOS, Linux, macOS, Windows, Google Fuchsia, and the web from a single codebase. Flutter uses the Dart programming language and offers a rich set of pre-built widgets and tools for building beautiful, natively compiled applications.",
        "category": "Mobile",
        "difficulty": "Intermediate"
    },
    {
        "id": 17,
        "title": "Kubernetes Container Orchestration",
        "content": "Kubernetes is an open-source container orchestration platform designed to automate the deployment, scaling, and management of containerized applications. It groups containers that make up an application into logical units for easy management and discovery. Kubernetes provides features like service discovery, load balancing, automated rollouts and rollbacks, and self-healing capabilities.",
        "category": "Cloud",
        "difficulty": "Advanced"
    },
    {
        "id": 18,
        "title": "Natural Language Processing",
        "content": "Natural language processing is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language, in particular how to program computers to process and analyze large amounts of natural language data. NLP techniques include sentiment analysis, named entity recognition, machine translation, and text summarization.",
        "category": "AI/ML",
        "difficulty": "Advanced"
    },
    {
        "id": 19,
        "title": "GraphQL API Development",
        "content": "GraphQL is a query language and runtime for APIs that was originally developed by Facebook. It provides a complete and understandable description of the data in your API and gives clients the power to ask for exactly what they need. GraphQL is designed to make APIs fast, flexible, and developer-friendly. It can be deployed in an integrated development environment known as GraphiQL.",
        "category": "Web",
        "difficulty": "Intermediate"
    },
    {
        "id": 20,
        "title": "PostgreSQL Database",
        "content": "PostgreSQL is a powerful, open source object-relational database system with over 30 years of active development that has earned it a strong reputation for reliability, feature robustness, and performance. It supports both SQL and JSON querying, provides advanced data types and supports stored procedures, triggers, and views. PostgreSQL is known for its stability and extensibility.",
        "category": "Database",
        "difficulty": "Intermediate"
    },
    {
        "id": 21,
        "title": "Swift Programming Language",
        "content": "Swift is a powerful and intuitive programming language created by Apple for building apps for iOS, Mac, Apple TV, and Apple Watch. Swift is designed to work with Apple's Cocoa and Cocoa Touch frameworks and the large body of Objective-C code written for Apple products. It combines the best in modern language thinking with wisdom from the wider Apple engineering culture.",
        "category": "Mobile",
        "difficulty": "Intermediate"
    },
    {
        "id": 22,
        "title": "Docker Containerization",
        "content": "Docker is a platform for developing, shipping, and running applications inside containers. Containers are lightweight and contain everything needed to run the software, including code, runtime, system tools, libraries, and settings. Docker enables developers to package applications and dependencies into standardized units for software development. It provides faster deployment and isolation between applications.",
        "category": "Cloud",
        "difficulty": "Intermediate"
    },
    {
        "id": 23,
        "title": "Computer Vision",
        "content": "Computer vision is an interdisciplinary scientific field that deals with how computers can gain high-level understanding from digital images or videos. From the perspective of engineering, it seeks to understand and automate tasks that the human visual system can do. Computer vision tasks include methods for acquiring, processing, analyzing, and understanding digital images.",
        "category": "AI/ML",
        "difficulty": "Advanced"
    },
    {
        "id": 24,
        "title": "REST API Design",
        "content": "REST is an architectural style for providing standards between computer systems on the web, making it easier for systems to communicate with each other. REST-compliant systems, often called RESTful systems, are characterized by the way they behave in terms of client-server relationship. These systems separate client and server, support stateless communication, and use standard HTTP methods.",
        "category": "Web",
        "difficulty": "Intermediate"
    },
    {
        "id": 25,
        "title": "Redis In-Memory Database",
        "content": "Redis is an open-source, in-memory data structure store used as a database, cache, and message broker with optional durability. Redis supports data structures such as strings, hashes, lists, sets, sorted sets with range queries, bitmaps, hyperloglogs, geospatial indexes, and streams. It provides high availability via Redis Sentinel and automatic partitioning with Redis Cluster.",
        "category": "Database",
        "difficulty": "Intermediate"
    },
    {
        "id": 26,
        "title": "Big Data Analytics",
        "content": "Big data refers to data sets that are too large or complex for traditional data processing software to handle efficiently. Big data analytics is the process of examining large data sets to uncover hidden patterns, unknown correlations, market trends, and other useful information. Technologies like Hadoop, Spark, and Kafka are commonly used for big data processing and analysis.",
        "category": "Data Science",
        "difficulty": "Advanced"
    },
    {
        "id": 27,
        "title": "Android App Development",
        "content": "Android app development is the process of creating applications for devices running the Android operating system. Android is the most popular mobile operating system worldwide, with a market share exceeding 70%. Developers use Java or Kotlin programming languages along with Android SDK to create mobile applications. The Android Studio IDE provides comprehensive tools for development.",
        "category": "Mobile",
        "difficulty": "Intermediate"
    },
    {
        "id": 28,
        "title": "DevOps Practices",
        "content": "DevOps is a set of practices that combines software development and IT operations. It aims to shorten the systems development life cycle and provide continuous delivery with high software quality. DevOps is complementary to agile software development; several DevOps aspects came from the agile way of working. Key practices include continuous integration, continuous delivery, and infrastructure as code.",
        "category": "Cloud",
        "difficulty": "Advanced"
    },
    {
        "id": 29,
        "title": "Network Security",
        "content": "Network security involves the prevention of unauthorized access to computer networks and the protection of data during transmission. Common network security measures include firewalls, intrusion detection systems, virtual private networks, and encryption protocols. Network security is critical for protecting sensitive information and preventing cyberattacks on organizations.",
        "category": "Security",
        "difficulty": "Advanced"
    },
    {
        "id": 30,
        "title": "Statistical Analysis",
        "content": "Statistical analysis is the collection, interpretation, and presentation of data to uncover patterns and trends. It is used in scientific research, business decision-making, and government policy. Common statistical methods include hypothesis testing, regression analysis, and Bayesian inference. Statistical software like R and Python's SciPy are widely used for data analysis.",
        "category": "Data Science",
        "difficulty": "Advanced"
    },
    {
        "id": 31,
        "title": "Go Programming Language",
        "content": "Go is a statically typed, compiled programming language designed at Google by Robert Griesemer, Rob Pike, and Ken Thompson. It is syntactically similar to C, but with memory safety, garbage collection, structural typing, and CSP-style concurrency. Go is widely used for cloud-native applications, microservices, and DevOps tools due to its simplicity and performance.",
        "category": "Programming",
        "difficulty": "Intermediate"
    },
    {
        "id": 32,
        "title": "Reinforcement Learning",
        "content": "Reinforcement learning is an area of machine learning concerned with how intelligent agents ought to take actions in an environment in order to maximize the notion of cumulative reward. Reinforcement learning is one of three basic machine learning paradigms, alongside supervised learning and unsupervised learning. It has been used successfully in game playing, robotics, and resource management.",
        "category": "AI/ML",
        "difficulty": "Advanced"
    }
]


class BM25:
    def __init__(
        self,
        documents: List[Dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        use_bm25plus: bool = False
    ):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.use_bm25plus = use_bm25plus
        self.tokenized_docs = []
        self.doc_lengths = []
        self.idf = {}
        self.avgdl = 0
        self.corpus_size = 0
        self._preprocess()

    def lemmatize(self, token: str) -> str:
        lemma = lemmatizer.lemmatize(token, pos='v')
        lemma = lemmatizer.lemmatize(lemma, pos='n')
        return lemma

    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = text.split()
        tokens = [
            self.lemmatize(t) for t in tokens
            if t not in STOPWORDS and t.isalpha() and len(t) > 1
        ]
        return tokens

    def _preprocess(self):
        for doc in self.documents:
            tokens = self.tokenize(doc["content"])
            self.tokenized_docs.append(tokens)
            self.doc_lengths.append(len(tokens))

        self.corpus_size = len(self.documents)
        self.avgdl = sum(self.doc_lengths) / self.corpus_size if self.doc_lengths else 0
        self._calculate_idf()

    def _calculate_idf(self):
        df = {}
        for tokens in self.tokenized_docs:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1

        for term, freq in df.items():
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1)

    def calculate_tf(self, tokens: List[str]) -> Dict[str, int]:
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        return tf

    def score(
        self,
        query: str,
        k1: Optional[float] = None,
        b: Optional[float] = None,
        use_bm25plus: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        k1 = k1 if k1 is not None else self.k1
        b = b if b is not None else self.b
        use_bm25plus = use_bm25plus if use_bm25plus is not None else self.use_bm25plus

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        results = []

        for i, doc in enumerate(self.documents):
            doc_tokens = self.tokenized_docs[i]
            doc_length = self.doc_lengths[i]
            tf = self.calculate_tf(doc_tokens)

            score = 0
            term_details = {}

            for term in query_tokens:
                if term in tf:
                    term_tf = tf[term]
                    idf = self.idf.get(term, 0)

                    norm_factor = 1 - b + b * (doc_length / self.avgdl) if self.avgdl > 0 else 1
                    numerator = term_tf * (k1 + 1)
                    denominator = term_tf + k1 * norm_factor

                    if use_bm25plus:
                        term_score = idf * (numerator / denominator + 1)
                    else:
                        term_score = idf * (numerator / denominator)

                    score += term_score
                    term_details[term] = {
                        "tf": term_tf,
                        "idf": round(idf, 4),
                        "norm_factor": round(norm_factor, 4),
                        "partial_score": round(term_score, 4)
                    }
                else:
                    term_details[term] = {
                        "tf": 0,
                        "idf": round(self.idf.get(term, 0), 4),
                        "norm_factor": 0,
                        "partial_score": 0
                    }

            results.append({
                "doc_id": doc["id"],
                "title": doc["title"],
                "content": doc["content"],
                "category": doc.get("category", "General"),
                "difficulty": doc.get("difficulty", "N/A"),
                "score": round(score, 4),
                "doc_length": doc_length,
                "term_details": term_details
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results


bm25 = BM25(DOCUMENTS)


class SearchRequest(BaseModel):
    query: str
    k1: float = 1.5
    b: float = 0.75
    use_bm25plus: bool = False
    page: int = 1
    per_page: int = 5


class SearchResponse(BaseModel):
    results: List[Dict[str, Any]]
    total: int
    page: int
    per_page: int
    total_pages: int
    query: str
    k1: float
    b: float
    use_bm25plus: bool
    avgdl: float
    idf_values: Dict[str, float]


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    html_path = os.path.join("templates", "index.html")
    return FileResponse(html_path, media_type="text/html")


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    try:
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        results = bm25.score(req.query, k1=req.k1, b=req.b, use_bm25plus=req.use_bm25plus)

        total = len([r for r in results if r["score"] > 0])
        total_pages = math.ceil(total / req.per_page) if total > 0 else 1

        start = (req.page - 1) * req.per_page
        end = start + req.per_page
        paginated_results = results[start:end]

        return SearchResponse(
            results=paginated_results,
            total=total,
            page=req.page,
            per_page=req.per_page,
            total_pages=total_pages,
            query=req.query,
            k1=req.k1,
            b=req.b,
            use_bm25plus=req.use_bm25plus,
            avgdl=round(bm25.avgdl, 2),
            idf_values={
                term: round(idf, 4)
                for term, idf in bm25.idf.items()
                if term in bm25.tokenize(req.query)
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def get_documents():
    try:
        return {
            "documents": DOCUMENTS,
            "doc_lengths": bm25.doc_lengths,
            "avgdl": round(bm25.avgdl, 2),
            "corpus_size": bm25.corpus_size,
            "categories": CATEGORIES,
            "idf": {term: round(idf, 4) for term, idf in bm25.idf.items()}
        }
    except Exception as e:
        logger.error(f"Error fetching documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    try:
        return {
            "doc_count": len(DOCUMENTS),
            "avgdl": round(bm25.avgdl, 2),
            "doc_lengths": bm25.doc_lengths,
            "total_terms": len(bm25.idf),
            "categories": CATEGORIES,
            "category_counts": {
                cat: sum(1 for d in DOCUMENTS if d.get("category") == cat)
                for cat in CATEGORIES
            }
        }
    except Exception as e:
        logger.error(f"Error fetching stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/suggestions")
async def get_suggestions(q: str = Query("", min_length=1)):
    try:
        query_tokens = bm25.tokenize(q)
        if not query_tokens:
            return {"suggestions": []}

        suggestions = set()
        for term in query_tokens:
            for idf_term in bm25.idf:
                if term in idf_term or idf_term.startswith(term):
                    suggestions.add(idf_term)
                    if len(suggestions) >= 10:
                        break
            if len(suggestions) >= 10:
                break

        return {"suggestions": list(suggestions)[:10]}
    except Exception as e:
        logger.error(f"Error fetching suggestions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "2.0.0"}