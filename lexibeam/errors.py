class DeadFrontier(ValueError):
    def __init__(self, position):
        self.position = position
        super().__init__(f'no legal path consumes frame {position}')


class Incomplete(ValueError):
    pass


class ProductOverflow(RuntimeError):
    def __init__(self, limit):
        self.limit = limit
        super().__init__(f'product graph exceeds the state limit of {limit}')
