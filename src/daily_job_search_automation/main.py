#!/usr/bin/env python
import argparse
import os
import sys
from dotenv import load_dotenv

from daily_job_search_automation.crew import DailyJobSearchAutomationCrew

load_dotenv()


def build_inputs(job_search_query: str, location: str, recipient_email: str) -> dict:
    return {
        'job_search_query': job_search_query,
        'location': location,
        'recipient_email': recipient_email,
    }


def require_openai_key() -> None:
    if not os.environ.get('OPENAI_API_KEY'):
        raise RuntimeError(
            'OPENAI_API_KEY is not set. Set it in your environment or in a .env file.'
        )


def run(job_search_query: str, location: str, recipient_email: str) -> None:
    """Run the crew with provided inputs."""
    require_openai_key()
    inputs = build_inputs(job_search_query, location, recipient_email)
    DailyJobSearchAutomationCrew().crew().kickoff(inputs=inputs)


def train(
    n_iterations: int,
    filename: str,
    job_search_query: str,
    location: str,
    recipient_email: str,
) -> None:
    """Train the crew for a given number of iterations."""
    require_openai_key()
    inputs = build_inputs(job_search_query, location, recipient_email)
    DailyJobSearchAutomationCrew().crew().train(
        n_iterations=n_iterations,
        filename=filename,
        inputs=inputs,
    )


def replay(task_id: str) -> None:
    """Replay the crew execution from a specific task."""
    require_openai_key()
    DailyJobSearchAutomationCrew().crew().replay(task_id=task_id)


def test(
    n_iterations: int,
    openai_model_name: str,
    job_search_query: str,
    location: str,
    recipient_email: str,
) -> None:
    """Test the crew execution and return the results."""
    require_openai_key()
    inputs = build_inputs(job_search_query, location, recipient_email)
    DailyJobSearchAutomationCrew().crew().test(
        n_iterations=n_iterations,
        openai_model_name=openai_model_name,
        inputs=inputs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the Daily Job Search Automation crew.'
    )
    subparsers = parser.add_subparsers(dest='command')

    default_input = {
        'job_search_query': os.environ.get('JOB_SEARCH_QUERY', 'sample_value'),
        'location': os.environ.get('LOCATION', 'sample_value'),
        'recipient_email': os.environ.get('RECIPIENT_EMAIL', 'sample_value'),
    }

    run_parser = subparsers.add_parser('run', help='Run the crew')
    run_parser.add_argument('--job-search-query', default=default_input['job_search_query'])
    run_parser.add_argument('--location', default=default_input['location'])
    run_parser.add_argument('--recipient-email', default=default_input['recipient_email'])

    train_parser = subparsers.add_parser('train', help='Train the crew')
    train_parser.add_argument('n_iterations', type=int, help='Number of training iterations')
    train_parser.add_argument('filename', help='Output training filename')
    train_parser.add_argument('--job-search-query', default=default_input['job_search_query'])
    train_parser.add_argument('--location', default=default_input['location'])
    train_parser.add_argument('--recipient-email', default=default_input['recipient_email'])

    replay_parser = subparsers.add_parser('replay', help='Replay a previous task execution')
    replay_parser.add_argument('task_id', help='Task ID to replay')

    test_parser = subparsers.add_parser('test', help='Test the crew')
    test_parser.add_argument('n_iterations', type=int, help='Number of test iterations')
    test_parser.add_argument('openai_model_name', help='OpenAI model name to use during testing')
    test_parser.add_argument('--job-search-query', default=default_input['job_search_query'])
    test_parser.add_argument('--location', default=default_input['location'])
    test_parser.add_argument('--recipient-email', default=default_input['recipient_email'])

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    return args


if __name__ == '__main__':
    args = parse_args()

    try:
        if args.command == 'run':
            run(args.job_search_query, args.location, args.recipient_email)
        elif args.command == 'train':
            train(
                args.n_iterations,
                args.filename,
                args.job_search_query,
                args.location,
                args.recipient_email,
            )
        elif args.command == 'replay':
            replay(args.task_id)
        elif args.command == 'test':
            test(
                args.n_iterations,
                args.openai_model_name,
                args.job_search_query,
                args.location,
                args.recipient_email,
            )
        else:
            raise ValueError(f'Unknown command: {args.command}')
    except Exception as e:
        raise RuntimeError(f'Execution failed: {e}')
