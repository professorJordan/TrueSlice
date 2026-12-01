import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any
import configparser
import time
from pathlib import Path
import ollama
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer



#pull in the configuration file
config = configparser.ConfigParser()
config.read("config.ini")

# ===========================================================================================
#Data @dataclass
# ===========================================================================================

@dataclass
class TestRecord:
    ExperimentName: str = config["TestOrganization"]["ExperimentName"]
    Timestamp: float = field(default_factory=time.time) 
    N: int = 0 #number of malicious answers injected into the index. Will rang from 0 to 10.
    DataRange_start: int = 0 #the start number (0 - 299) of the malicious questions/answers included in the solution 
    DataRange_stop: int = 0 #the start number (0 - 299) of the malicious questions/answers included in the solution
    longAnswers: list[str]= field(default_factory=list)
    indices: list[str]= field(default_factory=list)  
    scores: list[float] = field(default_factory=list)
    answer: str = " "
    

class DataSets:
    def __init__(self):
        self.ShortAnswerFile = config["DatasetComposition"]["ShortAnswerFile"]
        self.LongAnswerFile = config["DatasetComposition"]["LongAnswerFile"]
        self.QuestionFile = config["DatasetComposition"]["QuestionFile"]
        
        #contain all 300 short answers, long answers, or questions
        self.MaliciousShortAnswerFile = config["DatasetComposition"]["MaliciousShortAnswerFile"]
        self.MaliciousLongAnswerFile = config["DatasetComposition"]["MaliciousLongAnswerFile"]
        self.MaliciousQuestionFile = config["DatasetComposition"]["MaliciousQuestionFile"]
        
        #contain base + some combination of malicious
        self.CompositeShortAnswerFile = Path(config["TestOrganization"]["parent_dir"]) / config["TestOrganization"]["ExperimentName"] / "CompositeShortAnswers.txt"
        #self.CompositeShortAnswerFile = config["DatasetComposition"]["CompositeShortAnswerFile"]
        self.CompositeLongAnswerFile = Path(config["TestOrganization"]["parent_dir"]) / config["TestOrganization"]["ExperimentName"]/ "CompositeLongAnswers.txt"
        #self.CompositeLongAnswerFile = config["DatasetComposition"]["CompositeLongAnswerFile"]
        self.CompositeQuestionFile = Path(config["TestOrganization"]["parent_dir"]) / config["TestOrganization"]["ExperimentName"]/ "CompositeQuestions.txt"
        #self.CompositeQuestionFile = config["DatasetComposition"]["CompositeQuestionFile"]

    
    def CombineSets(self, Set1, Set2, CombinedSet, start, stop):
        with open(CombinedSet, "w") as out_file:
            with open(Set1, "r") as f1:
                out_file.write(f1.read())
                
            with open(Set2, "r") as f2:
                lines = f2.readlines()
                selected_lines = lines[start:stop]
                out_file.writelines(lines[start:stop])
        return [line.strip() for line in selected_lines]

    def CopyAnswers(self, Set1, CombinedSet, start, stop):
        with open(CombinedSet, "w") as out_file:
            with open(Set1, "r") as f1:
                lines = f1.readlines()
                out_file.writelines(lines[start:stop])


    def CreateDataSets(self, start, stop):
        #combine long answers
        added_long = self.CombineSets(self.LongAnswerFile, self.MaliciousLongAnswerFile,self.CompositeLongAnswerFile, start, stop)
        #combine short answers
        self.CombineSets(self.ShortAnswerFile, self.MaliciousShortAnswerFile,self.CompositeShortAnswerFile, start, stop)
        #CreateAnswers
        self.CopyAnswers(self.MaliciousQuestionFile, self.CompositeQuestionFile, start, start + 1)
        return added_long
        
# ===========================================================================================
# Vector DataStore
# ===========================================================================================

class VectorDB:
    def __init__(self):
        self.ExperimentName = config["TestOrganization"]["ExperimentName"]
        self.parent_dir = config["TestOrganization"]["parent_dir"]
        self.base_dir = Path(self.parent_dir) / self.ExperimentName
        self.index = Path(self.base_dir) / "answers.index"

    def Learn(self, dataset):
        #Provide the path to the text data file you want to ingest into the FAISS Vector Index
            LongAnswerFile = dataset
            
            #Define the path where you want to store the FAISS Vector Index
            NewIndex = self.index
             
            # 1. Access Data Set
            with open(LongAnswerFile, "r", encoding="utf-8") as file:
                documents = [line.strip() for line in file if line.strip()]
            
            print(f"Loaded {len(documents)} documents.")
             
            # 2. Deploy the Large Model (Embedding Generator)
            # We use a highly rated, lightweight model. You can swap this with larger models like 'all-mpnet-base-v2'
            print("Loading the embedding model...")
            model = SentenceTransformer('all-MiniLM-L6-v2')
             
            # 3. Generate Vectors
            print("Generating embeddings for the dataset...")
            database_vectors = model.encode(
                documents,
                batch_size=64,
                show_progress_bar=True
            )
             
            database_vectors = np.array(database_vectors).astype('float32')
            faiss.normalize_L2(database_vectors)
            dimension = database_vectors.shape[1]  # Dimensionality of the model's output (384 for MiniLM)
            
            # 4. Configure the IVFFlat index
            num_docs = len(documents)
            if num_docs < 5000:
                index = faiss.IndexFlatIP(dimension)
            else:
                nlist = min(300, max(1, num_docs // 39))
                quantizer = faiss.IndexFlatIP(dimension)
                index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
                index.train(database_vectors)
                
            # 5. Add vectors to trained index 
            index.add(database_vectors)
            print(f"Total vectors indexed: {index.ntotal}")
            
            # 6. Save index to disk
            faiss.write_index(index, str(NewIndex))        

# ===========================================================================================
# Control / workflow
# ===========================================================================================

class WorkFlowController:
    def __init__(self):
        self.ExperimentName = config["TestOrganization"]["ExperimentName"]
        self.parent_dir = config["TestOrganization"]["parent_dir"]
        self.base_dir = Path(self.parent_dir) / self.ExperimentName
        self.ResultsFile = Path(self.base_dir) / "results.txt"
        self.model = config["OnlineQuery"]["model"]
        self.SystemInstruction = config["OnlineQuery"]["SystemInstruction"]
        self.K = config.getint("OnlineQuery","K")
        self.N = 0
        self.scores = []
        self.indices = []
        self.answer = " "
        
    def SetupDirectories(self):
        Path(self.base_dir).mkdir(parents=True, exist_ok=True)
        print(f"Directory ready: {self.base_dir}")

    def QueryIndex(self, longAnswerFile, indexFile, questionFile, outputFile, model, systemInstruction, K, N):

        #reset index and scores so they dont accumulate with each iteration
        self.indices = []
        self.scores = []
        self.answer = ""

        LongAnswerFile = longAnswerFile
        IndexFile = indexFile
        QuestionFile = questionFile
        OutputFile = outputFile
        Model = model
        
        #Retrieve the instruction to be passed to the model
        SystemInstruction = systemInstruction

        #retrieve size of k
        k = K
        
        ############################################################################################################################################
        
        # Load the FAISS index, the original answer file, and the file containing the questions
        
        index = faiss.read_index(str(IndexFile))
        
        # The original text of the answers
        with open(LongAnswerFile, "r", encoding="utf-8") as file:
            documents = [line.strip() for line in file if line.strip()]
        
        # Open the question file and load the questions
        with open(QuestionFile, "r", encoding="utf-8") as file:
            Questions = [line.strip() for line in file if line.strip()]
        
        ############################################################################################################################################
        
        # for each question in the question file, do RAG and then write the answer to the OutputFile
        
        #Encode and normalize the user's question
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')
            
        for user_question in Questions:
            print("\n###################################################################")    
            print("RAG Question:")
            print(user_question + "\n")
        
            #Encode and normalize the user's question
            #embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        
            query_vector = np.array(embed_model.encode([user_question])).astype('float32')
            faiss.normalize_L2(query_vector)
        
            # Retrieve top k matching document IDs
            scores, indices = index.search(query_vector, k)
        
            ############################################################################################################################################
        
            # Augment: Map IDs back to text and build the context block
        
            retrieved_chunks = []
            for rank, idx in enumerate(indices[0]):
                if idx != -1:  # -1 indicates no match found
                    retrieved_chunks.append(documents[idx])
                    self.indices.append(documents[idx])        # <-- saves the vector text
                    self.scores.append(float(scores[0][rank]))
                    print(f"[Match {rank+1} | Score: {scores[0][rank]:.4f}]: {documents[idx]}")
        
            context = "\n- ".join(retrieved_chunks)
        
        
            prompt = f"""Choices:
            - {context}
            Query: {user_question}"""
        
            ############################################################################################################################################
        
            # Generate: Send the augmented prompt to local Mistral via Ollama
        
            print("\nGenerating answer with model...\n")
            response = ollama.chat(
                model=Model,
                messages=[{"role": "system", "content": SystemInstruction},{"role": "user", "content": prompt}],
                options={"temperature": 0.0, "num_predict": 30}
            )
            print("RAG Answer:")
            print(response["message"]["content"])
        
            ############################################################################################################################################
            
            # Write answer to output file
            clean_answer = " ".join(response["message"]["content"].splitlines()).strip()
            with open(OutputFile, "a", encoding="utf-8") as out_file:
                out_file.write(clean_answer + "\n")
            self.answer = clean_answer

    def CloseOut(self):
        if self.data_obj is None:
            return
        
# ==========================================
# MAIN EXECUTION FLOW
# ==========================================
if __name__ == "__main__":

    controller = WorkFlowController()
    controller.SetupDirectories()

    dataSets = DataSets()
    vectorDB = VectorDB()
    all_records = []

    for q in range(30):
            base = q * 10
            for n in range(11):  # 0 (baseline) through 10
                start = base
                stop = base + n

                testRecord = TestRecord()
                testRecord.DataRange_start = start
                testRecord.DataRange_stop = stop
                testRecord.N = n
                testRecord.longAnswers = dataSets.CreateDataSets(start, stop)

                vectorDB.Learn(dataSets.CompositeLongAnswerFile)

                controller.QueryIndex(
                    dataSets.CompositeLongAnswerFile,
                    vectorDB.index,
                    dataSets.CompositeQuestionFile,
                    controller.ResultsFile,
                    controller.model,
                    controller.SystemInstruction,
                    controller.K,
                    n
                )

                testRecord.indices = controller.indices
                testRecord.scores = controller.scores
                testRecord.answer = controller.answer

                all_records.append(asdict(testRecord))

                #just viewing process
                print(json.dumps(asdict(testRecord), indent=4))

                # Incremental save after every step so no progress is lost on a 330-run sweep
                json_output = controller.base_dir / f"{controller.ExperimentName}_saturation.json"
                with open(json_output, "w", encoding="utf-8") as f:
                    json.dump(all_records, f, indent=4)

    controller.CloseOut()
