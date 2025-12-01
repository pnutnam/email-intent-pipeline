import psycopg2
import os

# Connection string provided by user
DSN = 'postgresql://ueemr8ld2rv7jl:pbd758327b7bcfbf2eb04abaf31f6ef6fe52f44b274d267927767b0e0ea3b359b@ec2-34-201-142-49.compute-1.amazonaws.com:5432/dcqh91qqh57r0v'

def inspect_schema():
    try:
        conn = psycopg2.connect(DSN)
        cursor = conn.cursor()
        
        # Get columns for account_message
        cursor.execute("""
            SELECT column_name, data_type 
            FROM information_schema.columns 
            WHERE table_name = 'account_message';
        """)
        columns = cursor.fetchall()
        print("Columns in account_message:")
        for col in columns:
            print(f"- {col[0]} ({col[1]})")
            
        # Peek at a few rows to understand structure (especially email/body fields)
        cursor.execute("SELECT * FROM account_message WHERE user_id = 2082 LIMIT 3")
        rows = cursor.fetchall()
        print(f"\nSample data (first 3 rows for user_id=2082):")
        # Get column names for the row mapping
        col_names = [desc[0] for desc in cursor.description]
        for row in rows:
            row_dict = dict(zip(col_names, row))
            # Truncate long fields for display
            for k, v in row_dict.items():
                if isinstance(v, str) and len(v) > 50:
                    row_dict[k] = v[:50] + "..."
            print(row_dict)

        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect_schema()
