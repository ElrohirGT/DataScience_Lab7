from pyspark.sql import SparkSession
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

spark = SparkSession.builder.appName("MiApp").master("local[*]").getOrCreate()
sc = spark.sparkContext

rdd = sc.textFile("./constitution.txt")
print("Tenemos", rdd.count(), "líneas en el documento")

splittedLines = rdd.map(lambda line: line.split(" "))
print(splittedLines.take(3))

print(
    "No cumple con nuestro propósito debido a que es un array de 2 dimensiones cuando debería ser solamente un listado de palabras."
)

print("No, realmente solo conoceremos cuántas líneas hay.")

print(
    "Debemos remover signos de puntuación ya que no forman parte del texto de una palabra."
)
words_rdd = rdd.flatMap(lambda line: line.strip().split(" ")).filter(
    lambda word: word.isalnum()
)
print("Tenemos", words_rdd.count(), "palabras en el documento.")

longest_word = words_rdd.reduce(lambda a, b: a if len(a) > len(b) else b)
print("La palabra más larga es", longest_word)


print("Ahora necesitamos obtener las palabras más repetidas:")
keyval_rdd = words_rdd.map(lambda word: (word, 1))
wordCount = keyval_rdd.reduceByKey(lambda a, b: a + b)
sortedWords = wordCount.map(lambda x: (x[1], x[0])).sortByKey(ascending=False)
print("Las 5 palabras más repetidas son:", sortedWords.take(5))

print(
    "Ahora debemos remover las stop words para saber cuales son las palabras que más se repiten realmente."
)
stopwordsSet = set(stopwords.words("english"))
sortedWordsWithoutStop = sortedWords.filter(lambda pair: pair[1] not in stopwordsSet)
print(
    "Las 5 palabras más repetidas sin stop words son:", sortedWordsWithoutStop.take(5)
)
