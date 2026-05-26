"""Neo4j knowledge graph for music entities and relationships."""

from neo4j import GraphDatabase

from src.config import settings


class GraphStore:
    """Neo4j-based knowledge graph for music domain."""

    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    def close(self):
        """Close the database connection."""
        self.driver.close()

    # --- Write operations ---

    def add_composer(self, name: str, era: str = "", nationality: str = ""):
        """Add a composer node."""
        query = """
        MERGE (c:Composer {name: $name})
        SET c.era = $era, c.nationality = $nationality
        RETURN c
        """
        with self.driver.session() as session:
            session.run(query, name=name, era=era, nationality=nationality)

    def add_genre(self, name: str, period: str = ""):
        """Add a genre node."""
        query = """
        MERGE (g:Genre {name: $name})
        SET g.period = $period
        RETURN g
        """
        with self.driver.session() as session:
            session.run(query, name=name, period=period)

    def add_work(self, title: str, year: str = ""):
        """Add a musical work node."""
        query = """
        MERGE (w:Work {title: $title})
        SET w.year = $year
        RETURN w
        """
        with self.driver.session() as session:
            session.run(query, title=title, year=year)

    def add_relationship(self, from_name: str, from_label: str, to_name: str, to_label: str, relation: str):
        """Add a relationship between two nodes.

        Args:
            from_name: Name of source node.
            from_label: Label of source node (Composer, Genre, Work).
            to_name: Name of target node.
            to_label: Label of target node.
            relation: Relationship type (e.g., COMPOSED, BELONGS_TO, INFLUENCED).
        """
        query = f"""
        MATCH (a:{from_label} {{name: $from_name}})
        MATCH (b:{to_label} {{name: $to_name}})
        MERGE (a)-[r:{relation}]->(b)
        RETURN r
        """
        # Handle Work nodes which use 'title' instead of 'name'
        params = {"from_name": from_name, "to_name": to_name}
        if from_label == "Work":
            query = query.replace(f"(a:{from_label} {{name: $from_name}})", f"(a:{from_label} {{title: $from_name}})")
        if to_label == "Work":
            query = query.replace(f"(b:{to_label} {{name: $to_name}})", f"(b:{to_label} {{title: $to_name}})")

        with self.driver.session() as session:
            session.run(query, **params)

    # --- Read operations ---

    def query_composer_works(self, composer_name: str) -> list[dict]:
        """Get all works by a composer."""
        query = """
        MATCH (c:Composer {name: $name})-[:COMPOSED]->(w:Work)
        RETURN w.title AS title, w.year AS year
        ORDER BY w.year
        """
        with self.driver.session() as session:
            result = session.run(query, name=composer_name)
            return [dict(record) for record in result]

    def query_genre_composers(self, genre_name: str) -> list[dict]:
        """Get all composers in a genre."""
        query = """
        MATCH (c:Composer)-[:BELONGS_TO]->(g:Genre {name: $name})
        RETURN c.name AS name, c.era AS era, c.nationality AS nationality
        """
        with self.driver.session() as session:
            result = session.run(query, name=genre_name)
            return [dict(record) for record in result]

    def query_influences(self, composer_name: str) -> dict:
        """Get who influenced and who was influenced by a composer."""
        influenced_by_query = """
        MATCH (c:Composer {name: $name})<-[:INFLUENCED]-(other:Composer)
        RETURN other.name AS name
        """
        influenced_query = """
        MATCH (c:Composer {name: $name})-[:INFLUENCED]->(other:Composer)
        RETURN other.name AS name
        """
        with self.driver.session() as session:
            influenced_by = [dict(r) for r in session.run(influenced_by_query, name=composer_name)]
            influenced = [dict(r) for r in session.run(influenced_query, name=composer_name)]
            return {
                "influenced_by": [r["name"] for r in influenced_by],
                "influenced": [r["name"] for r in influenced],
            }

    def find_related_works(self, work_title: str, max_depth: int = 2) -> list[dict]:
        """Find related works through graph traversal.

        Useful for recommendations.
        """
        query = """
        MATCH (w:Work {title: $title})<-[:COMPOSED]-(c:Composer)-[:COMPOSED]->(other:Work)
        WHERE other.title <> $title
        RETURN other.title AS title, c.name AS composer, 'same_composer' AS reason
        UNION
        MATCH (w:Work {title: $title})<-[:COMPOSED]-(c:Composer)-[:BELONGS_TO]->(g:Genre)<-[:BELONGS_TO]-(other_c:Composer)-[:COMPOSED]->(other:Work)
        WHERE other.title <> $title
        RETURN other.title AS title, other_c.name AS composer, 'same_genre' AS reason
        LIMIT 10
        """
        with self.driver.session() as session:
            result = session.run(query, title=work_title)
            return [dict(record) for record in result]

    def free_query(self, cypher: str, params: dict | None = None) -> list[dict]:
        """Run a free-form Cypher query (for flexible graph exploration)."""
        with self.driver.session() as session:
            result = session.run(cypher, **(params or {}))
            return [dict(record) for record in result]

    # --- Seed data ---

    def seed_example_data(self):
        """Seed the graph with example music data.

        TODO: Replace with data extracted from your PDF books.
        """
        # Genres
        self.add_genre("Baroque", "1600-1750")
        self.add_genre("Classical", "1750-1820")
        self.add_genre("Romantic", "1820-1900")
        self.add_genre("Impressionism", "1875-1925")
        self.add_genre("Jazz", "1900-present")

        # Composers
        self.add_composer("Johann Sebastian Bach", "Baroque", "German")
        self.add_composer("Wolfgang Amadeus Mozart", "Classical", "Austrian")
        self.add_composer("Ludwig van Beethoven", "Classical/Romantic", "German")
        self.add_composer("Claude Debussy", "Impressionism", "French")
        self.add_composer("Duke Ellington", "Jazz", "American")

        # Relationships: Composer -> Genre
        self.add_relationship("Johann Sebastian Bach", "Composer", "Baroque", "Genre", "BELONGS_TO")
        self.add_relationship("Wolfgang Amadeus Mozart", "Composer", "Classical", "Genre", "BELONGS_TO")
        self.add_relationship("Ludwig van Beethoven", "Composer", "Classical", "Genre", "BELONGS_TO")
        self.add_relationship("Ludwig van Beethoven", "Composer", "Romantic", "Genre", "BELONGS_TO")
        self.add_relationship("Claude Debussy", "Composer", "Impressionism", "Genre", "BELONGS_TO")
        self.add_relationship("Duke Ellington", "Composer", "Jazz", "Genre", "BELONGS_TO")

        # Influences
        self.add_relationship("Johann Sebastian Bach", "Composer", "Wolfgang Amadeus Mozart", "Composer", "INFLUENCED")
        self.add_relationship("Wolfgang Amadeus Mozart", "Composer", "Ludwig van Beethoven", "Composer", "INFLUENCED")

        # Works
        self.add_work("The Well-Tempered Clavier", "1722")
        self.add_work("Symphony No. 40", "1788")
        self.add_work("Symphony No. 9", "1824")
        self.add_work("Clair de Lune", "1890")
        self.add_work("Take the A Train", "1941")

        # Composer -> Work
        self.add_relationship("Johann Sebastian Bach", "Composer", "The Well-Tempered Clavier", "Work", "COMPOSED")
        self.add_relationship("Wolfgang Amadeus Mozart", "Composer", "Symphony No. 40", "Work", "COMPOSED")
        self.add_relationship("Ludwig van Beethoven", "Composer", "Symphony No. 9", "Work", "COMPOSED")
        self.add_relationship("Claude Debussy", "Composer", "Clair de Lune", "Work", "COMPOSED")
        self.add_relationship("Duke Ellington", "Composer", "Take the A Train", "Work", "COMPOSED")
